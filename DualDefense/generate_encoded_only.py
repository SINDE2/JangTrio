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

# ★★★ (수정 1) 새 데이터셋 경로 ★★★
DATA_PATH = '/data/dohyeon/ada_0/train/'
LOAD_PATH = './save/ckpt-new/best_model.pt'
# ★★★ (수정 2) 새 결과물 폴더 경로 ★★★
OUTPUT_PATH = './save/train_dataset_all_encoded/'

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
os.makedirs(OUTPUT_PATH, exist_ok=True) # 최상위 출력 폴더는 미리 생성

# --- 2. "모든" 사진을 로드할 커스텀 데이터셋 ---
class FlatImageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform

        # 모든 하위 폴더(**)를 재귀적(recursive=True)으로 검색
        self.image_paths = sorted(glob.glob(os.path.join(root_dir, '**', '*.jpg'), recursive=True))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]

        # ★★★ (수정 3) 파일명 대신 '상대 경로'를 반환 ★★★
        # (예: 'n00002/photo_A.jpg')
        relative_path = os.path.relpath(img_path, self.root_dir)

        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Warning: Error loading image {img_path}: {e}. Skipping.")
            return torch.zeros(3, 160, 160), "error/error_image.jpg"

        if self.transform:
            image = self.transform(image)

        return image, relative_path # 이미지와 '상대 경로' 반환

# --- 3. 모델 로드 ---
print(f"Loading model from {LOAD_PATH}")
model = DualDefense(30, in_channels=3, device=device)

try:
    model.encoder.load_state_dict(torch.load(LOAD_PATH)['encoder'], strict=False)
except FileNotFoundError:
    print(f"ERROR: Model file not found at {LOAD_PATH}")
    print("Please run train.py first to generate best_model.pt")
    exit()
except Exception as e:
    print(f"ERROR: Failed to load model weights: {e}")
    exit()

model.encoder.eval()

# --- 4. 데이터 로더 준비 ---
transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor()
])
dataset = FlatImageDataset(root_dir=DATA_PATH, transform=transform)
loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)

if len(dataset) == 0:
    print(f"ERROR: Found 0 images in {DATA_PATH}")
    exit()

print(f"Found {len(dataset)} images in {DATA_PATH}")
print(f"Generating {len(dataset)} encoded images... (This will take time)")

# --- 5. 메인 루프 (폴더 구조 유지) ---
for image_batch, relative_path_batch in tqdm(loader, desc=f"Encoding {len(dataset)} images"):
    try:
        relative_path = relative_path_batch[0] # (예: 'n00002/photo_A.jpg')

        if "error/error_image.jpg" in relative_path:
            continue

        original_image = image_batch.to(device)

        # ★★★ (수정 4) 저장 경로 재구성 ★★★

        # 1. 원본 하위 폴더 경로 (예: 'n00002')
        relative_dir = os.path.dirname(relative_path)

        # 2. 원본 파일명 (예: 'photo_A')
        base_name = os.path.splitext(os.path.basename(relative_path))[0]

        # 3. 최종 저장될 폴더 (예: './save/train_dataset_all_encoded/n00002')
        final_output_dir = os.path.join(OUTPUT_PATH, relative_dir)

        # 4. (핵심) 저장 전에 하위 폴더 생성 (이미 있으면 무시)
        os.makedirs(final_output_dir, exist_ok=True)

        # 5. 최종 저장될 파일 경로
        save_path = os.path.join(final_output_dir, f"encoded_{base_name}.png")

        # 워터마크 삽입 (Encode)
        message = torch.randint(0, 2, (1, 30), dtype=torch.float).to(device)
        encoded_image = model.encode(original_image, message)

        # 6. 최종 경로에 저장
        save_image(encoded_image, save_path)

    except Exception as e:
        print(f"\nError processing {relative_path_batch}: {e}")
        print("Skipping this file.")

print(f"\n--- All Encoding Finished! ---")
print(f"All {len(dataset)} encoded files are saved in: {OUTPUT_PATH} (with subfolders)")