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
import lpips
import glob
from PIL import Image
from DiffJPEG import DiffJPEG
from facenet_pytorch import InceptionResnetV1
import torch.nn.functional as F
from dataset160 import split_dataset
from DualDefense_gan_fs160 import DualDefense
from torchvision.utils import save_image
import kornia.augmentation as K

# --- ★★★ 1. GPU 0번으로 강제 설정 ★★★ ---
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- ★★★ 2. 서버 경로로 수정 ★★★ ---
A_PATH = '/data/dohyeon/ada_0/lfw-deepfunneled/lfw-deepfunneled/'
CAGE_PATH = '/data/dohyeon/ada_0/lfw-deepfunneled/lfw-deepfunneled/'
SAVE_PATH = './save/'
# --- ★★★ 3. 훈련된 모델 경로 추가 ★★★ ---
LOAD_PATH = './save/ckpt-new/best_model.pt'


def set_seed(random_seed):
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    # torch.cuda.manual_seed_all(random_seed) # if use multi-GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    random.seed(random_seed)


set_seed(0)

model = DualDefense(15, in_channels=3, device=device)

transform_test = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor()
])

# --- ★★★ (에러 수정 1) batch_size=16으로 여기서 지정 ★★★ ---
_, _, test_dataset_A = split_dataset(A_PATH, train_transform=transform_test, test_transform=transform_test)
test_loader_A = DataLoader(test_dataset_A, batch_size=16, shuffle=False, num_workers=4)

_, _, test_dataset_B = split_dataset(CAGE_PATH, train_transform=transform_test, test_transform=transform_test)
test_loader_B = DataLoader(test_dataset_B, batch_size=1, shuffle=False, num_workers=4)


def psnr_cal(img1, img2):
    img1 = np.float64(img1)
    img2 = np.float64(img2)
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return 100
    PIXEL_MAX = 255.0
    return 20 * np.log10(PIXEL_MAX / np.sqrt(mse))


def lpips_cal(img1, img2, loss_fn_vgg):
    img1 = img1.to(device)
    img2 = img2.to(device)
    LPIPS = loss_fn_vgg(img1, img2)
    return LPIPS.detach().cpu().numpy()


def validate(val_loader_A, val_loader_B, model, loss_fn_vgg, with_bit=False):
    model.encoder.eval()
    model.decoder.eval()
    model.adv_model.eval()

    total_psnr = 0
    total_lpips = 0
    total_bit_error = 0
    total_imgs = 0

    pbar = tqdm(zip(val_loader_A, val_loader_B), total=len(val_loader_A))
    for data_A, data_B in pbar:
        images_A = data_A.to(device)
        images_B = data_B.to(device)

        batch_size = images_A.size(0)
        total_imgs += batch_size

        message = torch.randint(0, 2, (images_A.size(0), 15), dtype=torch.float).to(device)

        encoded_images = model.encode(images_A, message)
        decoded_message = model.decode(encoded_images)

        # PSNR & LPIPS
        encoded_images_cpu = (encoded_images.detach().cpu().numpy() * 255).astype(np.uint8)
        images_A_cpu = (images_A.cpu().numpy() * 255).astype(np.uint8)

        for i in range(batch_size):
            total_psnr += psnr_cal(images_A_cpu[i].transpose(1, 2, 0), encoded_images_cpu[i].transpose(1, 2, 0))

        total_lpips += lpips_cal(images_A, encoded_images, loss_fn_vgg).sum()

        # Bit error
        decoded_message = (decoded_message > 0.5).float()
        total_bit_error += (decoded_message != message).sum().item()

    avg_psnr = total_psnr / total_imgs
    avg_lpips = total_lpips / total_imgs
    avg_bit_error = total_bit_error / (total_imgs * 15)

    return avg_psnr, avg_lpips, avg_bit_error

def test(load_path):
    # Model load
    model.encoder.load_state_dict(torch.load(load_path)['encoder'], strict=False)
    model.decoder.load_state_dict(torch.load(load_path)['decoder'], strict=False)

    # LPIPS function
    loss_fn_vgg = lpips.LPIPS(net='vgg').to(device)

    # Attack functions
    jpeg = DiffJPEG(height=160, width=160, differentiable=True, quality=50).to(device)
    crop_fr = K.RandomResizedCrop((160, 160), scale=(0.5, 0.6))

    identity = nn.Identity().to(device)

    attacks = [
        ('Clean', identity),
        ('JPEG', jpeg),
        ('Crop', crop_fr),
        ('Dropout', nn.Dropout(0.5)),
    ]

    # --- ★★★ (에러 수정 2) 에러가 발생한 이 줄을 삭제함 ★★★ ---
    # test_loader_A.batch_size = 16

    results = {}

    for attack_name, attack_fn in attacks:
        model.encoder.eval()
        model.decoder.eval()
        model.adv_model.eval()

        total_psnr = 0
        total_lpips = 0
        total_bit_error = 0
        total_imgs = 0

        pbar = tqdm(test_loader_A, desc=f"Testing with {attack_name}")
        for images_A in pbar:
            images_A = images_A.to(device)

            batch_size = images_A.size(0)
            total_imgs += batch_size

            message = torch.randint(0, 2, (images_A.size(0), 15), dtype=torch.float).to(device)

            encoded_images = model.encode(images_A, message)

            # Apply attack
            attacked_images = attack_fn(encoded_images)

            decoded_message = model.decode(attacked_images)

            # PSNR & LPIPS (compare original A with attacked encoded image)
            attacked_images_cpu = (attacked_images.detach().cpu().numpy() * 255).astype(np.uint8)
            images_A_cpu = (images_A.cpu().numpy() * 255).astype(np.uint8)

            for i in range(batch_size):
                total_psnr += psnr_cal(images_A_cpu[i].transpose(1, 2, 0), attacked_images_cpu[i].transpose(1, 2, 0))

            total_lpips += lpips_cal(images_A, attacked_images, loss_fn_vgg).sum()

            # Bit error
            decoded_message = (decoded_message > 0.5).float()
            total_bit_error += (decoded_message != message).sum().item()

        avg_psnr = total_psnr / total_imgs
        avg_lpips = total_lpips / total_imgs
        avg_bit_error = total_bit_error / (total_imgs * 15)

        results[attack_name] = (avg_psnr, avg_lpips, avg_bit_error)

        print(f"--- Results for {attack_name} ---")
        print(f"Avg PSNR: {avg_psnr:.4f}")
        print(f"Avg LPIPS: {avg_lpips:.4f}")
        print(f"Avg Bit Error: {avg_bit_error:.4f}")

    # Save results to a file
    result_file_path = os.path.join(SAVE_PATH, "test_results.txt")
    with open(result_file_path, "w") as f:
        f.write("Attack, PSNR, LPIPS, BitError\n")
        for attack_name, metrics in results.items():
            f.write(f"{attack_name}, {metrics[0]:.4f}, {metrics[1]:.4f}, {metrics[2]:.4f}\n")
    print(f"Test results saved to {result_file_path}")

    # Save sample images
    sample_images = next(iter(test_loader_A)).to(device)
    sample_message = torch.randint(0, 2, (sample_images.size(0), 15), dtype=torch.float).to(device)
    sample_encoded = model.encode(sample_images, sample_message)

    save_image(sample_images, os.path.join(SAVE_PATH, "test_original.png"))
    save_image(sample_encoded, os.path.join(SAVE_PATH, "test_encoded.png"))

    # Save attacked images
    for attack_name, attack_fn in attacks:
        if attack_name != 'Clean':
            sample_attacked = attack_fn(sample_encoded)
            save_image(sample_attacked, os.path.join(SAVE_PATH, f"test_attacked_{attack_name}.png"))

    print(f"Sample images saved in '{SAVE_PATH}' folder.")

def test_jpeg():
    model.encoder.load_state_dict(torch.load('/f/0626/result/save/ckpt-new/0714-casia-0004266-0010736_1_0.5_final.pt')['encoder'], strict=False)
    model.decoder.load_state_dict(torch.load('/f/0626/result/save/ckpt-new/0714-casia-0004266-0010736_1_0.5_final.pt')['decoder'], strict=False)

    loss_fn_vgg = lpips.LPIPS(net='vgg').to(device)

    jpeg_list = [30, 40, 50, 60, 70, 80, 90]

    for q in jpeg_list:
        jpeg = DiffJPEG(height=160, width=160, differentiable=True, quality=q).to(device)

        model.encoder.eval()
        model.decoder.eval()
        model.adv_model.eval()

        total_psnr = 0
        total_lpips = 0
        total_bit_error = 0
        total_imgs = 0

        pbar = tqdm(test_loader_A)
        for data_A in pbar:
            images_A = data_A.to(device)

            batch_size = images_A.size(0)
            total_imgs += batch_size

            message = torch.randint(0, 2, (images_A.size(0), 15), dtype=torch.float).to(device)

            encoded_images = model.encode(images_A, message)

            # Apply attack
            attacked_images = jpeg(encoded_images)

            decoded_message = model.decode(attacked_images)

            # PSNR & LPIPS
            attacked_images_cpu = (attacked_images.detach().cpu().numpy() * 255).astype(np.uint8)
            images_A_cpu = (images_A.cpu().numpy() * 255).astype(np.uint8)

            for i in range(batch_size):
                total_psnr += psnr_cal(images_A_cpu[i].transpose(1, 2, 0), attacked_images_cpu[i].transpose(1, 2, 0))

            total_lpips += lpips_cal(images_A, attacked_images, loss_fn_vgg).sum()

            # Bit error
            decoded_message = (decoded_message > 0.5).float()
            total_bit_error += (decoded_message != message).sum().item()

        avg_psnr = total_psnr / total_imgs
        avg_lpips = total_lpips / total_imgs
        avg_bit_error = total_bit_error / (total_imgs * 15)

        print(f"--- Results for JPEG Quality {q} ---")
        print(f"Avg PSNR: {avg_psnr:.4f}")
        print(f"Avg LPIPS: {avg_lpips:.4f}")
        print(f"Avg Bit Error: {avg_bit_error:.4f}")

def test_crop():
    model.encoder.load_state_dict(torch.load('/f/0626/result/save/ckpt-new/0714-casia-0004266-0010736_1_0.5_final.pt')['encoder'], strict=False)
    model.decoder.load_state_dict(torch.load('/f/0626/result/save/ckpt-new/0714-casia-0004266-0010736_1_0.5_final.pt')['decoder'], strict=False)

    loss_fn_vgg = lpips.LPIPS(net='vgg').to(device)

    crop_scales = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    for scale in crop_scales:
        crop_fr = K.RandomResizedCrop((160, 160), scale=(scale, scale + 0.01))

        model.encoder.eval()
        model.decoder.eval()
        model.adv_model.eval()

        total_psnr = 0
        total_lpips = 0
        total_bit_error = 0
        total_imgs = 0

        pbar = tqdm(test_loader_A)
        for data_A in pbar:
            images_A = data_A.to(device)

            batch_size = images_A.size(0)
            total_imgs += batch_size

            message = torch.randint(0, 2, (images_A.size(0), 15), dtype=torch.float).to(device)

            encoded_images = model.encode(images_A, message)

            # Apply attack
            attacked_images = crop_fr(encoded_images)

            decoded_message = model.decode(attacked_images)

            # PSNR & LPIPS
            attacked_images_cpu = (attacked_images.detach().cpu().numpy() * 255).astype(np.uint8)
            images_A_cpu = (images_A.cpu().numpy() * 255).astype(np.uint8)

            for i in range(batch_size):
                total_psnr += psnr_cal(images_A_cpu[i].transpose(1, 2, 0), attacked_images_cpu[i].transpose(1, 2, 0))

            total_lpips += lpips_cal(images_A, attacked_images, loss_fn_vgg).sum()

            # Bit error
            decoded_message = (decoded_message > 0.5).float()
            total_bit_error += (decoded_message != message).sum().item()

        avg_psnr = total_psnr / total_imgs
        avg_lpips = total_lpips / total_imgs
        avg_bit_error = total_bit_error / (total_imgs * 15)

        print(f"--- Results for Crop Scale {scale} ---")
        print(f"Avg PSNR: {avg_psnr:.4f}")
        print(f"Avg LPIPS: {avg_lpips:.4f}")
        print(f"Avg Bit Error: {avg_bit_error:.4f}")

def test_dropout():
    model.encoder.load_state_dict(torch.load('/f/0626/result/save/ckpt-new/0714-casia-0004266-0010736_1_0.5_final.pt')['encoder'], strict=False)
    model.decoder.load_state_dict(torch.load('/f/0626/result/save/ckpt-new/0714-casia-0004266-0010736_1_0.5_final.pt')['decoder'], strict=False)

    loss_fn_vgg = lpips.LPIPS(net='vgg').to(device)

    dropout_rates = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    for rate in dropout_rates:
        dropout = nn.Dropout(rate)

        model.encoder.eval()
        model.decoder.eval()
        model.adv_model.eval()

        total_psnr = 0
        total_lpips = 0
        total_bit_error = 0
        total_imgs = 0

        pbar = tqdm(test_loader_A)
        for data_A in pbar:
            images_A = data_A.to(device)

            batch_size = images_A.size(0)
            total_imgs += batch_size

            message = torch.randint(0, 2, (images_A.size(0), 15), dtype=torch.float).to(device)

            encoded_images = model.encode(images_A, message)

            # Apply attack
            attacked_images = dropout(encoded_images)

            decoded_message = model.decode(attacked_images)

            # PSNR & LPIPS
            attacked_images_cpu = (attacked_images.detach().cpu().numpy() * 255).astype(np.uint8)
            images_A_cpu = (images_A.cpu().numpy() * 255).astype(np.uint8)

            for i in range(batch_size):
                total_psnr += psnr_cal(images_A_cpu[i].transpose(1, 2, 0), attacked_images_cpu[i].transpose(1, 2, 0))

            total_lpips += lpips_cal(images_A, attacked_images, loss_fn_vgg).sum()

            # Bit error
            decoded_message = (decoded_message > 0.5).float()
            total_bit_error += (decoded_message != message).sum().item()

        avg_psnr = total_psnr / total_imgs
        avg_lpips = total_lpips / total_imgs
        avg_bit_error = total_bit_error / (total_imgs * 15)

        print(f"--- Results for Dropout Rate {rate} ---")
        print(f"Avg PSNR: {avg_psnr:.4f}")
        print(f"Avg LPIPS: {avg_lpips:.4f}")
        print(f"Avg Bit Error: {avg_bit_error:.4f}")


def test_all():
    checkpoint_paths = glob.glob('/f/0626/result/save/ckpt-new/*.pt')

    loss_fn_vgg = lpips.LPIPS(net='vgg').to(device)

    identity = nn.Identity().to(device)
    jpeg = DiffJPEG(height=160, width=160, differentiable=True, quality=50).to(device)
    crop_fr = K.RandomResizedCrop((160, 160), scale=(0.5, 0.6))

    attacks = [
        ('Clean', identity),
        ('JPEG', jpeg),
        ('Crop', crop_fr),
        ('Dropout', nn.Dropout(0.5)),
    ]

    for load_path in checkpoint_paths:
        print(f"--- Testing checkpoint: {load_path} ---")
        try:
            model.encoder.load_state_dict(torch.load(load_path)['encoder'], strict=False)
            model.decoder.load_state_dict(torch.load(load_path)['decoder'], strict=False)
        except Exception as e:
            print(f"Failed to load checkpoint {load_path}: {e}")
            continue

        results = {}

        for attack_name, attack_fn in attacks:
            model.encoder.eval()
            model.decoder.eval()
            model.adv_model.eval()

            total_psnr = 0
            total_lpips = 0
            total_bit_error = 0
            total_imgs = 0

            pbar = tqdm(test_loader_A, desc=f"Testing {attack_name}")
            for data_A in pbar:
                images_A = data_A.to(device)

                batch_size = images_A.size(0)
                total_imgs += batch_size

                message = torch.randint(0, 2, (images_A.size(0), 15), dtype=torch.float).to(device)

                encoded_images = model.encode(images_A, message)
                attacked_images = attack_fn(encoded_images)
                decoded_message = model.decode(attacked_images)

                attacked_images_cpu = (attacked_images.detach().cpu().numpy() * 255).astype(np.uint8)
                images_A_cpu = (images_A.cpu().numpy() * 255).astype(np.uint8)

                for i in range(batch_size):
                    total_psnr += psnr_cal(images_A_cpu[i].transpose(1, 2, 0), attacked_images_cpu[i].transpose(1, 2, 0))

                total_lpips += lpips_cal(images_A, attacked_images, loss_fn_vgg).sum()

                decoded_message = (decoded_message > 0.5).float()
                total_bit_error += (decoded_message != message).sum().item()

            avg_psnr = total_psnr / total_imgs
            avg_lpips = total_lpips / total_imgs
            avg_bit_error = total_bit_error / (total_imgs * 15)

            results[attack_name] = (avg_psnr, avg_lpips, avg_bit_error)
            print(f"{attack_name} - PSNR: {avg_psnr:.4f}, LPIPS: {avg_lpips:.4f}, Bit Error: {avg_bit_error:.4f}")

        # Log results for this checkpoint
        log_filename = os.path.basename(load_path).replace('.pt', '_results.txt')
        log_path = os.path.join(SAVE_PATH, 'test_logs', log_filename)
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, 'w') as f:
            f.write("Attack, PSNR, LPIPS, BitError\n")
            for attack_name, metrics in results.items():
                f.write(f"{attack_name}, {metrics[0]:.4f}, {metrics[1]:.4f}, {metrics[2]:.4f}\n")
        print(f"Results for {load_path} saved to {log_path}")

if __name__ == '__main__':
    # test_jpeg()
    # test_crop()
    # test_dropout()
    # test_all()

    # --- ★★★ 4. 이 함수만 실행하도록 변경 ★★★ ---
    test(LOAD_PATH)