# Dual Defense
This is the code for paper: 
"Dual Defense: Adversarial, Traceable, and Invisible Robust Watermarking Against Face Swapping," in IEEE Transactions on Information Forensics and Security, vol. 19, pp. 4628-4641, 2024. 
https://ieeexplore.ieee.org/document/10486948

# INTRODUCTION


Our work proposes a novel active defense method Dual Defense based on robust adversarial watermark. Dual Defense embeds a robust adversarial watermark into the carrier facial image at one time, thereby destroying the deep face swapping model while tracking the copyright of the facial image.

# Model Architecture

## Our Model 

![image](https://github.com/Xming-zzz/DualDefense/assets/55829247/ba9afe39-c9b2-40ab-afd1-ddbfa051042f)

## Victim Model

You can download the faceswap model through the official link: https://github.com/Oldpan/Faceswap-Deepfake-Pytorch

## Face Recognition Model

The FaceNet model is used for performance evaluation and can be downloaded through the official link: https://github.com/davidsandberg/facenet

# Requirements
The core packages we use in the project and their version information are as follows:

kornia==0.6.12

numpy==1.22.3

pandas==1.3.5

torch==1.12.0

torchvision==0.13.0

## Train

```
python train.py
```

## Test

```
python test.py
```



# DualDefense 프로젝트 실행 가이드--------여기서부터 장트리오 가이드임

이 문서는 DualDefense 프로젝트의 환경 설정 및 실행 방법을 안내합니다.

---

## 1. 사전 준비: 데이터셋 구성

1.  **[LFW 데이터셋](https://www.kaggle.com/datasets/atulanandjha/lfw-deepfunneled)**을 다운로드합니다.
2.  프로젝트 최상위 폴더에 **`LFW_dataset`**이라는 이름의 폴더를 생성합니다.
3.  다운로드한 데이터셋의 압축을 해제한 뒤, 모든 인물 사진 폴더(`Aaron_Eckhart` 등)들을 `LFW_dataset` 폴더 바로 아래에 위치시킵니다.

#### 올바른 폴더 구조
```
📁 JangTrio/
├── 📁 LFW_dataset/
│   ├── 📁 Aaron_Eckhart/
│   ├── 📁 Aaron_Guiel/
│   └── ... (수천 개의 인물 폴더)
└── 📄 train.py
```

---

## 2. 실행 환경 선택

이 프로젝트는 **GPU** 또는 **CPU** 환경에서 실행할 수 있습니다. 본인의 환경에 맞는 가이드를 따라주세요.

### 2-1. GPU 환경 (권장)
-   **요구사항**: NVIDIA GPU (RTX 20, 30, 40 시리즈 권장)
-   **특징**: 빠른 속도로 모델을 훈련할 수 있습니다.

#### GPU 환경 설정

1.  **Python 3.9** 버전을 설치합니다. (설치 시 `Add Python 3.9 to PATH` 옵션 체크 필수)

2.  프로젝트 폴더에서 터미널을 열고, **가상환경을 생성 및 활성화**합니다.
    ```cmd
    :: Python 3.9 버전으로 가상환경 생성
    py -3.9 -m venv venv

    :: 가상환경 활성화
    .\venv\Scripts\activate
    ```

3.  아래 두 명령어를 순서대로 실행하여 **필수 라이브러리를 설치**합니다.
    ```bash
    # 1. PyTorch (GPU 버전) 설치
    pip install torch==1.12.0+cu113 torchvision==0.13.0+cu113 --extra-index-url [https://download.pytorch.org/whl/cu113](https://download.pytorch.org/whl/cu113)

    # 2. 나머지 라이브러리 설치
    pip install kornia==0.6.12 numpy==1.22.3 pandas opencv-python Pillow lpips face-alignment facenet-pytorch matplotlib
    ```

#### GPU 버전 실행
환경 설정이 완료되면, 터미널에서 아래 명령어로 훈련을 시작합니다.
```bash
python train.py --epoch 50
```
---

### 2-2. CPU 환경
-   **요구사항**: NVIDIA GPU가 없는 경우
-   **특징**: 훈련 속도가 매우 느리므로, 코드 테스트 및 디버깅 용도로 적합합니다.

#### CPU 환경 설정

1.  **Python 3.9** 버전을 설치합니다. (설치 시 `Add Python 3.9 to PATH` 옵션 체크 필수)

2.  프로젝트 폴더에서 터미널을 열고, **가상환경을 생성 및 활성화**합니다.
    ```cmd
    :: Python 3.9 버전으로 가상환경 생성
    py -3.9 -m venv venv

    :: 가상환경 활성화
    .\venv\Scripts\activate
    ```

3.  아래 두 명령어를 순서대로 실행하여 **필수 라이브러리를 설치**합니다.
    ```bash
    # 1. PyTorch (CPU 버전) 설치
    pip install torch==1.12.0+cpu torchvision==0.13.0+cpu --extra-index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)

    # 2. 나머지 라이브러리 설치
    pip install kornia==0.6.12 numpy==1.22.3 pandas opencv-python Pillow lpips face-alignment facenet-pytorch matplotlib
    ```

#### CPU 버전 실행
환경 설정이 완료되면, 터미널에서 아래 명령어로 훈련을 시작합니다.
```bash
python train.py --epoch 50
```
