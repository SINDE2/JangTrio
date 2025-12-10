import torch
import os
import glob
import csv
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

# ★★★ 중요: 사용자님의 모델 파일 임포트 ★★★
from DualDefense_gan_fs160 import DualDefense

# ==============================================================================
# [설정 영역] 서버 경로 및 파라미터
# ==============================================================================
# 1. 분석할 이미지 폴더 (FaceSwap 결과물이 들어있는 곳)
#    (이 경로 아래에 있는 모든 jpg, png 파일을 다 찾아냅니다)
FACESWAP_DATA_PATH = '/data/dohyeon/ada_0/faceswap_results/converted/converted'

# 2. 학습된 모델(Best Model) 경로
#    (아까 train.py로 학습시킨 그 파일)
MODEL_PATH = './save/ckpt-new/best_model.pt'

# 3. 결과 저장할 파일 이름 (현재 폴더에 저장됨)
OUTPUT_CSV = 'decoded_results_faceswap.csv'

# 4. ★★★ 핵심 설정 (논문 방식) ★★★
#    우리가 30비트로 ID를 만들기로 했으므로 반드시 30이어야 합니다.
MESSAGE_LEN = 30
BATCH_SIZE = 32
# ==============================================================================

# GPU 설정
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- 데이터셋 클래스 (폴더 내 모든 이미지 재귀 탐색) ---
class FlatImageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        # jpg, png, jpeg 대소문자 구분 없이 모두 찾기
        self.image_paths = sorted(
            glob.glob(os.path.join(root_dir, '**', '*.jpg'), recursive=True) +
            glob.glob(os.path.join(root_dir, '**', '*.png'), recursive=True) +
            glob.glob(os.path.join(root_dir, '**', '*.jpeg'), recursive=True)
        )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        # CSV에 기록할 때, /faceswap_results/ 뒷부분 경로만 깔끔하게 저장
        relative_path = os.path.relpath(img_path, self.root_dir)

        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Warning: Error loading {img_path}: {e}")
            return torch.zeros(3, 160, 160), "error"

        if self.transform:
            image = self.transform(image)

        return image, relative_path

def main():
    print(f"Using device: {device}")
    print(f"Looking for images in: {FACESWAP_DATA_PATH}")

    # 1. 전처리 설정 (논문/학습과 동일하게 160x160)
    transform = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
    ])

    # 2. 데이터셋 로드
    dataset = FlatImageDataset(FACESWAP_DATA_PATH, transform=transform)
    if len(dataset) == 0:
        print(f"ERROR: 해당 경로에서 이미지를 하나도 못 찾았습니다!")
        print(f"경로 확인: {FACESWAP_DATA_PATH}")
        return

    print(f"Found {len(dataset)} images. Loading Decoder...")
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # 3. 모델 초기화 (30비트 설정)
    #    DualDefense 클래스 내부에서 self.decoder = Decoder(30)을 생성함
    model = DualDefense(message_size=MESSAGE_LEN, in_channels=3, device=device)

    # 4. 체크포인트 로드 (train.py의 저장 방식에 맞춤)
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=device)

        # train.py는 {'encoder': ..., 'decoder': ...} 형태로 저장함
        if 'decoder' in checkpoint:
             model.decoder.load_state_dict(checkpoint['decoder'])
             # encoder는 필요 없지만 에러 방지용으로 로드하거나 무시해도 됨
             if 'encoder' in checkpoint:
                 model.encoder.load_state_dict(checkpoint['encoder'])

        # 만약 다른 방식(state_dict 전체)으로 저장된 경우
        elif 'decoder_state_dict' in checkpoint:
             model.decoder.load_state_dict(checkpoint['decoder_state_dict'])
        else:
             # 통째로 저장된 경우
             model.load_state_dict(checkpoint, strict=False)

        print("Model loaded successfully!")

    except FileNotFoundError:
        print(f"ERROR: 모델 파일이 없습니다: {MODEL_PATH}")
        return
    except Exception as e:
        print(f"ERROR: 모델 로드 중 오류 발생: {e}")
        return

    model.to(device)
    model.eval() # 평가 모드 (필수!)

    print("Start Decoding (Tracking User IDs)...")

    # 5. 디코딩 실행 및 CSV 저장
    with open(OUTPUT_CSV, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)

        # 헤더 작성: [Filename, Bit_0, Bit_1, ..., Bit_29, Predicted_Decimal_ID]
        # (비트를 10진수 ID로 변환한 값도 같이 저장해주면 보기 편함)
        header = ['Filename'] + [f'Bit_{i}' for i in range(MESSAGE_LEN)] + ['Decoded_ID_Decimal']
        writer.writerow(header)

        with torch.no_grad():
            for images, paths in tqdm(loader):
                images = images.to(device)

                # ★ 핵심: 디코더 통과 (이미지 -> 30비트 확률) ★
                # model.decode()는 내부적으로 self.decoder(image)를 호출함
                predicted_messages = model.decode(images)

                # 확률 > 0.5 이면 1, 아니면 0으로 변환 (Thresholding)
                predicted_bits = (predicted_messages > 0.5).float().cpu().numpy()

                for i in range(len(paths)):
                    if paths[i] == "error": continue

                    # 0과 1의 리스트로 변환
                    bits_list = list(map(int, predicted_bits[i]))

                    # (옵션) 비트를 10진수 ID로 변환 (예: 101 -> 5)
                    # 추적을 쉽게 하기 위함
                    bit_string = "".join(str(b) for b in bits_list)
                    decimal_id = int(bit_string, 2)

                    # CSV에 한 줄 쓰기
                    row = [paths[i]] + bits_list + [decimal_id]
                    writer.writerow(row)

    print(f"\nDecoding Finished! Results saved to: {os.path.abspath(OUTPUT_CSV)}")
    print("이 CSV 파일을 열어서 User ID가 제대로 추적되는지 확인하세요.")

if __name__ == '__main__':
    main()