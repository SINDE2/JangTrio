# DualDefense: 딥페이크 방어 워터마킹 프로젝트

본 프로젝트는 DualDefense 아키텍처를 구현하여, 인물 사진에 사람 눈에는 보이지 않는 특수 워터마크를 삽입하는 AI 모델을 훈련합니다.  
이 워터마크는 딥페이크 생성 AI가 얼굴의 특징을 학습하는 것을 방해하여, 결과적으로 딥페이크 합성을 방어하거나 실패하게 만드는 것을 목표로 합니다.

---

## 핵심 결과물
- 워터마크 삽입/해독 AI 모델 (best_model.pt)
- best_model.pt를 사용하여 LFW 데이터셋 5,749명의 대표 사진에 워터마크를 삽입한 결과물 (all_5749_encoded_only 폴더)

---

## ⚙️ 1. 환경 설정 (Installation)

본 프로젝트는 Python 3.13 및 PyTorch (cu121) 환경에서 개발되었습니다.  
venv와 같은 가상환경 사용을 강력히 권장합니다.

### 1-1. 권장 설치 방법 (requirements.txt)

프로젝트에 필요한 모든 라이브러리는 requirements.txt 파일에 명시되어 있습니다.  
아래 명령어 한 줄로 모든 의존성을 설치할 수 있습니다.

```bash
# (venv) 가상환경이 활성화된 상태에서 실행
pip install -r requirements.txt
(참고: requirements.txt 파일은 서버의 (venv) 가상환경에서 pip freeze > requirements.txt 명령어를 통해 생성되었습니다.)

1-2. 전체 라이브러리 목록 (참고용)
requirements.txt에 포함된 전체 라이브러리 목록입니다.
torch 및 nvidia 관련 패키지는 GPU(CUDA) 환경이 올바르게 설정되었음을 보여줍니다.

ini
코드 복사
certifi==2025.10.5
charset-normalizer==3.4.4
contourpy==1.3.3
cycler==0.12.1
face-alignment==1.4.1
facenet-pytorch==2.5.3
filelock==3.19.1
fonttools==4.60.1
fsspec==2025.9.0
idna==3.11
imageio==2.37.0
Jinja2==3.1.6
kiwisolver==1.4.9
kornia==0.6.12
lazy_loader==0.4
llvmlite==0.45.1
lpips==0.1.4
MarkupSafe==3.0.2
matplotlib==3.10.7
mpmath==1.3.0
networkx==3.5
numba==0.62.1
numpy==2.2.6
nvidia-cublas-cu12==12.8.4.1
nvidia-cuda-cupti-cu12==12.8.90
nvidia-cuda-nvrtc-cu12==12.8.93
nvidia-cuda-runtime-cu12==12.8.90
nvidia-cudnn-cu12==9.10.2.21
nvidia-cufft-cu12==11.3.3.83
nvidia-cufile-cu12==1.13.1.3
nvidia-curand-cu12==10.3.9.90
nvidia-cusolver-cu12==11.7.3.90
nvidia-cusparse-cu12==12.5.8.93
nvidia-cusparselt-cu12==0.7.1
nvidia-nccl-cu12==2.27.5
nvidia-nvjitlink-cu12==12.8.93
nvidia-nvshmem-cu12==3.3.20
nvidia-nvtx-cu12==12.8.90
opencv-python==4.12.0.88
packaging==25.0
pandas==2.3.3
pillow==12.0.0
pyparsing==3.2.5
python-dateutil==2.9.0.post0
pytz==2025.2
requests==2.32.5
scikit-image==0.25.2
scipy==1.16.2
setuptools==70.2.0
six==1.17.0
sympy==1.14.0
tifffile==2025.10.16
torch==2.9.0
torchvision==0.24.0
tqdm==4.67.1
triton==3.5.0
typing_extensions==4.15.0
tzdata==2025.2
urllib3==2.5.0
🚀 2. 사용 방법 (How-to-Use: 전체 워크플로우)
이 프로젝트는 **"훈련" → "테스트" → "데이터 준비" → "최종 생성"**의 4단계로 진행됩니다.

1단계: AI 모델 훈련 (train.py)
가장 먼저, 워터마크를 생성할 Encoder와 이를 해독할 Decoder를 훈련시켜야 합니다.

명령어

bash
코드 복사
python train.py --epoch 50
동작
LFW 데이터셋(13,233장)을 50 Epoch 동안 훈련합니다.

결과
훈련 중 가장 성능이 좋았던 모델이 ./save/ckpt-new/best_model.pt로 저장됩니다.

2단계: 훈련된 모델 성능 테스트 (test_fs.py)
훈련된 best_model.pt가 실제 공격(JPEG, Crop 등)에 얼마나 강인한지 수치로 검증합니다.

명령어

bash
코드 복사
python test_fs.py
동작
4가지 시나리오(Clean, JPEG, Crop, Dropout)로 best_model.pt의 성능을 테스트합니다.

결과

./save/test_results.txt: 3가지 평가지표(PSNR, LPIPS, Bit Error)가 기록된 성능 보고서가 생성됩니다.

./save/test_*.png: 원본/인코딩/공격 이미지가 샘플 사진으로 저장됩니다.

3단계: 인물별 대표 사진 준비 (extract_one.py)
최종 결과물을 생성하기 위해, LFW 데이터셋 13,233장 중 **인물별 대표 사진 1장씩(총 5,749장)**을 추출합니다.

명령어

bash
코드 복사
python extract_one.py
동작
SOURCE_DIR를 스캔하여 각 인물 폴더의 첫 번째 사진을 TARGET_DIR로 복사합니다.

결과
TARGET_DIR (예: /data/dohyeon/ada_0/lfw_one_per_person/)에 5,749장의 대표 사진이 준비됩니다.

4단계: 5,749장 전체 워터마크 삽입 (generate_encoded_only.py)
최종 단계입니다. 1단계의 best_model.pt와 3단계의 5,749장 사진을 사용해, 워터마크가 삽입된 최종 결과물을 생성합니다.

명령어

bash
코드 복사
python generate_encoded_only.py
동작
5,749장의 사진을 한 장씩 Encoder에 통과시켜 워터마크를 삽입하고 개별 파일로 저장합니다.

결과
OUTPUT_PATH (예: ./save/all_5749_encoded_only/)에 워터마크가 삽입된 5,749장의 .png 파일이 생성됩니다.

🔬 3. 코드 구조 및 동작 원리 (How it Works)
본 프로젝트는 GAN(적대적 생성 신경망)을 기반으로 하며, 각 .py 파일은 명확한 역할을 수행합니다.

3-1. 핵심 훈련 로직 (GAN 프레임워크)
훈련(train.py)은 두 팀의 AI가 경쟁하는 방식으로 진행됩니다.

팀 1: 방어팀 (Encoder / Decoder)

encoder_fs.py (워터마크 삽입기): ResNetUNet 구조. 원본 이미지와 메시지를 받아, 티 나지 않게 워터마크를 삽입(Encode)합니다.

decoder_fs.py (워터마크 해독기): CNN 구조. 이미지를 입력받아 숨겨진 메시지를 추출(Decode)합니다.

팀 2: 공격팀 (Discriminator / DFModel)

discriminator.py ('가짜' 판별자): 원본과 워터마크 삽입 이미지를 구별하도록 훈련됩니다. Encoder는 이 판별자를 속여야 합니다.

df_model.py ('딥페이크' 판별자): FaceNet 기반의 안면 인식 AI. Encoder는 이 AI가 얼굴 인식을 실패하도록 이미지를 교란시켜야 합니다.

메인 스크립트

train.py (훈련소): 프로젝트의 핵심 엔진. 위 4개의 AI를 불러와 50 Epoch 동안 경쟁(GAN) 훈련을 실행하고, 최종적으로 best_model.pt를 생성합니다.

DualDefense_gan_fs160.py (통합 컨트롤러): 위 4개의 개별 네트워크를 DualDefense라는 하나의 클래스로 묶어 train.py가 쉽게 관리할 수 있도록 합니다.

3-2. 데이터 및 유틸리티
dataset160.py (데이터 준비기): LFW 원본 폴더(13,233장)를 스캔하여 train, val, test 세트로 분할하고 PyTorch DataLoader에 연결합니다.

DiffJPEG.py (훈련용 공격도구): train.py 내부에서 '미분 가능한 JPEG 압축' 공격을 시뮬레이션합니다. Encoder가 이 공격을 받고도 메시지를 보존하도록 훈련시키는(강인성 훈련) 핵심 유틸리티입니다.

3-3. 실행 및 평가 스크립트
test_fs.py (성능 평가기): train.py가 만든 best_model.pt를 불러와 4가지 공격(Clean, JPEG, Crop, Dropout)에 대한 **성능 리포트(test_results.txt)**와 샘플 이미지를 생성합니다.

extract_one.py (데이터 추출기): LFW 13,233장에서 인물별 대표 사진 5,749장을 추출하여 별도 폴더로 복사합니다.

generate_encoded_only.py (최종 결과물 생성기): best_model.pt와 5,749장의 대표 사진을 사용해, 워터마크가 삽입된 5,749장의 최종 방어 이미지를 생성합니다.

yaml
코드 복사

---
