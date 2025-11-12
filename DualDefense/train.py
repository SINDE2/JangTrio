import torch
import os
import random
import argparse
from tqdm import tqdm
from torchvision import transforms
from torch.utils.data import DataLoader
from torch import optim
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.autograd import Variable
import datetime

# --- 우리 프로젝트에 맞게 수정한 파일들 ---
from DiffJPEG import DiffJPEG
from dataset160 import split_dataset
from DualDefense_gan_fs160 import DualDefense
from facenet_pytorch import InceptionResnetV1

def main():
    # --- ★★★ 사용자님 서버 경로로 수정 ★★★ ---
    # lfw-deepfunneled 폴더가 두 번 중첩된 경로를 정확히 지정
    A_PATH = '/data/dohyeon/ada_0/lfw-deepfunneled/lfw-deepfunneled/'
    CAGE_PATH = '/data/dohyeon/ada_0/lfw-deepfunneled/lfw-deepfunneled/'
    SAVE_PATH = './save/' # 결과물은 현재 폴더에 저장
    # ----------------------------------

    run_timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    SAVE_IMG_PATH = os.path.join(SAVE_PATH, 'img', run_timestamp)
    SAVE_LOSS_PATH = os.path.join(SAVE_PATH, 'loss')
    SAVE_CKPT_PATH = os.path.join(SAVE_PATH, 'ckpt-new')

    os.makedirs(SAVE_IMG_PATH, exist_ok=True)
    os.makedirs(SAVE_LOSS_PATH, exist_ok=True)
    os.makedirs(SAVE_CKPT_PATH, exist_ok=True)

    f_print_path = os.path.join(SAVE_LOSS_PATH, "training_log.txt")
    CHECKPOINT_PATH = os.path.join(SAVE_CKPT_PATH, "latest_checkpoint.pt")

    def set_seed(random_seed):
        torch.manual_seed(random_seed)
        torch.cuda.manual_seed(random_seed) # GPU 사용
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        np.random.seed(random_seed)
        random.seed(random_seed)
    set_seed(0)

    parser = argparse.ArgumentParser(description='DualDefense Training')
    parser.add_argument('--batch_size', default=16, type=int, help='batch size')
    parser.add_argument('--lr', default=0.00005, type=float, help='learning rate')
    parser.add_argument('--epoch', default=50, type=int, help='epochs')
    parser.add_argument('--start_decode', default=5, type=int, help='epoch to start training decoder')
    parser.add_argument('--message_size', default=15, type=int, help='msg size')
    # --- ★★★ 0번 GPU를 기본값으로 설정 ★★★ ---
    parser.add_argument('--gpus', default='0', type=str, help='id of gpus to use')
    args = parser.parse_args()

    # --- ★★★ 0번 GPU만 보이도록 환경 변수 설정 ★★★ ---
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    # GPU 자동 감지
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 코드가 0번 GPU만 인식하는지 확인
    if torch.cuda.is_available():
        print(f"Current GPU: {torch.cuda.get_device_name(0)}")

    model = DualDefense(args.message_size, in_channels=3, device=device)

    transform_train = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.RandomHorizontalFlip(0.5),
    ])
    transform_test = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor()
    ])

    # 서버 성능을 위해 num_workers=4 로 설정
    train_dataset_A, val_dataset_A, _ = split_dataset(A_PATH, train_transform=transform_train, test_transform=transform_test)
    train_loader_A = DataLoader(train_dataset_A, batch_size=args.batch_size, shuffle=True, num_workers=4)
    train_dataset_B, val_dataset_B, _ = split_dataset(CAGE_PATH, train_transform=transform_train, test_transform=transform_test)
    train_loader_B = DataLoader(train_dataset_B, batch_size=args.batch_size, shuffle=True, num_workers=4)

    opt = optim.Adam(list(model.encoder.parameters()) + list(model.decoder.parameters()), lr=args.lr)
    opt_discriminator = optim.Adam(model.adv_model.parameters(), lr=args.lr)
    criterion = torch.nn.MSELoss()
    message_criterion = torch.nn.BCELoss()
    adversarial_loss = torch.nn.BCELoss()

    start_epoch = 0
    min_val_loss = float('inf')
    train_loss_plot = []

    if os.path.exists(CHECKPOINT_PATH):
        print(f"Resuming training from checkpoint: {CHECKPOINT_PATH}")
        checkpoint = torch.load(CHECKPOINT_PATH) # GPU로 바로 로드

        model.encoder.load_state_dict(checkpoint['encoder_state_dict'])
        model.decoder.load_state_dict(checkpoint['decoder_state_dict'])
        model.adv_model.load_state_dict(checkpoint['adv_model_state_dict'])

        opt.load_state_dict(checkpoint['optimizer_state_dict'])
        opt_discriminator.load_state_dict(checkpoint['discriminator_optimizer_state_dict'])

        start_epoch = checkpoint['epoch'] + 1
        min_val_loss = checkpoint['min_val_loss']
        train_loss_plot = checkpoint['train_loss_plot']

        print(f"Resumed from Epoch {start_epoch + 1}. Previous min loss: {min_val_loss:.6f}")
        with open(f_print_path, "a") as f:
             f.write(f"\n--- Training Resumed at Epoch {start_epoch + 1} ---\n")
    else:
        print("No checkpoint found. Starting training from scratch.")
        with open(f_print_path, "w") as f:
             f.write(f"--- New Training Started ({run_timestamp}) ---\n")

    for i in range(start_epoch, args.epoch):
        model.encoder.train()
        model.decoder.train()
        model.adv_model.train()

        epoch_d_loss, epoch_g_img_loss, epoch_g_msg_loss = 0, 0, 0

        pbar = tqdm(zip(train_loader_A, train_loader_B), total=len(train_loader_A), desc=f"Epoch {i + 1}/{args.epoch}")
        for data_A, data_B in pbar:
            images = data_A.to(device)

            valid = Variable(torch.Tensor(images.size(0), 1).fill_(1.0), requires_grad=False).to(device)
            fake = Variable(torch.Tensor(images.size(0), 1).fill_(0.0), requires_grad=False).to(device)
            message = torch.randint(0, 2, (images.size(0), args.message_size), dtype=torch.float).to(device)

            opt_discriminator.zero_grad()
            encoded_images = model.encode(images, message)
            real_loss = adversarial_loss(model.adv(images), valid)
            fake_loss = adversarial_loss(model.adv(encoded_images.detach()), fake)
            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            opt_discriminator.step()

            opt.zero_grad()
            encoded_images_for_g = model.encode(images, message)
            g_adv_loss = adversarial_loss(model.adv(encoded_images_for_g), valid)
            g_img_loss = criterion(encoded_images_for_g, images)

            if i >= args.start_decode:
                decoded_message = model.decode(encoded_images_for_g)
                g_msg_loss = message_criterion(decoded_message, message)
                loss = g_adv_loss * 0.1 + g_img_loss * 0.8 + g_msg_loss * 0.1
            else:
                loss = g_adv_loss * 0.1 + g_img_loss * 0.9
                g_msg_loss = torch.tensor(0)

            loss.backward()
            opt.step()

            epoch_d_loss += d_loss.item()
            epoch_g_img_loss += g_img_loss.item()
            epoch_g_msg_loss += g_msg_loss.item()

        avg_d_loss = epoch_d_loss / len(train_loader_A)
        avg_img_loss = epoch_g_img_loss / len(train_loader_A)
        avg_msg_loss = epoch_g_msg_loss / len(train_loader_A)

        log_message = f"D_loss: {avg_d_loss:.6f} | G_img_loss: {avg_img_loss:.6f} | G_msg_loss: {avg_msg_loss:.6f}"
        print(log_message)
        with open(f_print_path, "a") as f:
            f.write(f"[Epoch {i+1}/{args.epoch}] " + log_message + "\n")

        train_loss_plot.append(avg_img_loss + avg_msg_loss)

        current_loss = avg_img_loss + avg_msg_loss
        if current_loss < min_val_loss and i > args.start_decode:
            min_val_loss = current_loss
            torch.save({
                "encoder": model.encoder.state_dict(),
                "decoder": model.decoder.state_dict(),
            }, os.path.join(SAVE_CKPT_PATH, f"best_model.pt"))
            print(f"Best model saved at epoch {i+1} with loss: {min_val_loss:.6f}")

        torch.save({
            'epoch': i,
            'encoder_state_dict': model.encoder.state_dict(),
            'decoder_state_dict': model.decoder.state_dict(),
            'adv_model_state_dict': model.adv_model.state_dict(),
            'optimizer_state_dict': opt.state_dict(),
            'discriminator_optimizer_state_dict': opt_discriminator.state_dict(),
            'min_val_loss': min_val_loss,
            'train_loss_plot': train_loss_plot
        }, CHECKPOINT_PATH)
        print(f"Epoch {i+1} checkpoint saved to {CHECKPOINT_PATH}")

    torch.save({
        "encoder": model.encoder.state_dict(),
        "decoder": model.decoder.state_dict(),
    }, os.path.join(SAVE_CKPT_PATH, f"final_model.pt"))
    print("Final model saved.")

    plt.figure(figsize=(10, 5))
    plt.plot(train_loss_plot, label="Total Train Loss (Image + Message)")
    plt.title("Training Loss Over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(SAVE_LOSS_PATH, f"loss_plot_final.png"))
    plt.close()

    print(f"Training finished. Models and logs are saved in '{SAVE_PATH}' folder.")

if __name__ == '__main__':
    main()