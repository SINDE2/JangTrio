import torch
import os
import glob
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from torchvision.utils import save_image
import random
import numpy as np

# DualDefense.py 파일이 같은 폴더에 있어야 함
from DualDefense_gan_fs160 import DualDefense

def set_seed(random_seed):
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    random.seed(random_seed)

set_seed(0)

# --- 1. 경로 설정 ---
print("Initializing...")
# (1단계에서 만든 5,749장 대표 사진 폴더)
DATA_PATH = '/data/dohyeon/ada_0/lfw_one_per_person/'
LOAD_PATH = './save/ckpt-new/best_model.pt'
# (Encode 결과물 5,749장이 저장될 새 폴더)
OUTPUT_PATH = './save/all_5749_encoded_only/'

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
os.makedirs(OUTPUT_PATH, exist_ok=True)

# --- 2. 5,749장 사진을 로드할 커스텀 데이터셋 ---
class FlatImageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = sorted(glob.glob(os.path.join(root_dir, '*.jpg')))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img_filename = os.path.basename(img_path)
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, img_filename # 이미지와 '파일 이름' 반환

# --- 3. 모델 로드 ---
print(f"Loading model from {LOAD_PATH}")
model = DualDefense(15, in_channels=3, device=device)
model.encoder.load_state_dict(torch.load(LOAD_PATH)['encoder'], strict=False)
model.encoder.eval() # 테스트(평가) 모드

# --- 4. 데이터 로더 준비 ---
transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor()
])
dataset = FlatImageDataset(root_dir=DATA_PATH, transform=transform)
# 1장씩 처리 (batch_size=1)
loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)
print(f"Found {len(dataset)} images in {DATA_PATH}")
print(f"Generating {len(dataset)} encoded images... (This will take time)")

# --- 5. 메인 루프 (5,749번 반복) ---
for image_batch, filename_batch in tqdm(loader, desc="Encoding 5,749 images"):
    try:
        original_image = image_batch.to(device)
        filename = filename_batch[0] # batch_size=1
        base_name = os.path.splitext(filename)[0]

        # 워터마크 삽입 (Encode)
        message = torch.randint(0, 2, (1, 15), dtype=torch.float).to(device)
        encoded_image = model.encode(original_image, message)

        # 결과물 저장 (Encode만)
        save_image(encoded_image, os.path.join(OUTPUT_PATH, f"encoded_{base_name}.png"))

    except Exception as e:
        print(f"\nError processing {filename_batch}: {e}")
        print("Skipping this file.")

print(f"\n--- All Encoding Finished! ---")
print(f"All {len(dataset)} encoded files are saved in: {OUTPUT_PATH}")