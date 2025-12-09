<div id="top">

<div align="left">

# JANGTRIO

*보이지 않는 워터마크로 디지털 미디어를 방어하고 추적하는 프로젝트*

*사용 기술 스택:*

<img src="https://img.shields.io/badge/Markdown-000000.svg?style=flat&logo=Markdown&logoColor=white" alt="Markdown">
<img src="https://img.shields.io/badge/Python-3776AB.svg?style=flat&logo=Python&logoColor=white" alt="Python">
<img src="https://img.shields.io/badge/TensorFlow-FF6F00.svg?style=flat&logo=TensorFlow&logoColor=white" alt="TensorFlow">
<img src="https://img.shields.io/badge/scikitlearn-F7931E.svg?style=flat&logo=scikit-learn&logoColor=white" alt="scikitlearn">
<img src="https://img.shields.io/badge/NumPy-013243.svg?style=flat&logo=NumPy&logoColor=white" alt="NumPy">
<img src="https://img.shields.io/badge/tqdm-FFC107.svg?style=flat&logo=tqdm&logoColor=black" alt="tqdm">

</div>

---

## 목차

- [프로젝트 개요](#프로젝트-개요)
- [핵심 기능](#핵심-기능)
- [디렉터리 구조](#디렉터리-구조)
- [시작하기](#시작하기)
  - [사전 준비](#사전-준비)
  - [설치](#설치)
- [사용법](#사용법)
  - [1. FaceSwap 파이프라인 (pipeline/)](#1-faceswap-파이프라인-pipeline)
  - [2. DualDefense 워터마킹 (DualDefense/)](#2-dualdefense-워터마킹-dualdefense)
- [테스트](#테스트)
- [향후 계획](#향후-계획)

---

## 프로젝트 개요

**JangTrio** 는 딥페이크 환경에서 **워터마킹 + 노이즈 패턴 분석 + 딥페이크 생성/탐지 파이프라인**을 한 번에 실험할 수 있도록 만든 연구용 프로젝트입니다.

주요 목표:

- 얼굴 합성(딥페이크)이 들어간 이미지/영상에 **보이지 않는 워터마크를 삽입**하고,
- 공격(압축, 크롭 등) 이후에도 **메시지 복원 및 품질 평가**를 수행하며,
- FaceSwap 파이프라인과 DualDefense 워터마킹 모델을 연결해서  
  **“생성 → 조작 → 방어·탐지”** 전체 흐름을 실험할 수 있게 만드는 것.

---

## 핵심 기능

|      | 항목                | 내용                                                                                   |
| :--- | :------------------ | :------------------------------------------------------------------------------------- |
| ⚙️  | **아키텍처**        | FaceSwap 파이프라인, DualDefense 워터마킹, 유틸리티 모듈을 분리한 모듈형 구조         |
| 🔩 | **코드 구조**        | 역할별 디렉터리(`pipeline/`, `DualDefense/` 등)와 스크립트로 구성                    |
| 📄 | **문서화**           | 이 README를 통해 전반적인 사용법, 구조, 실행 방법 제공                              |
| 🔌 | **외부 연동**        | TensorFlow, PyTorch 계열, scikit-learn, OpenCV 등 ML·이미지 처리 라이브러리 활용     |
| 🧩 | **모듈성**           | FaceSwap, 워터마킹, 시각화, 평가 등을 각각의 스크립트로 나누어 필요 부분만 선택 사용 |
| 🧪 | **실험/연구용**      | 다양한 데이터셋, 파라미터 설정을 바꿔가며 실험하기 좋도록 스크립트 기반 설계         |
| ⚡️  | **성능**            | NumPy, GPU 가속(가능한 환경) 사용, tqdm로 진행률 표시                               |
| 🔐 | **보안/워터마킹**    | 눈에 보이지 않는 방식으로 이미지에 정보 삽입, 공격 후 복원 성능 평가                |
| 📦 | **의존성 관리**      | `requirements.txt`를 통해 Python 패키지 일괄 설치                                     |

---

## 디렉터리 구조

> 실제 구조는 프로젝트 진행에 따라 조금씩 변경될 수 있습니다. 핵심만 정리했습니다.

```text
JangTrio/
├─ README.md                # 이 문서
├─ requirements.txt         # Python 의존성 목록
├─ pipeline/                # FaceSwap 전체 파이프라인 관련 스크립트
│  ├─ FF_scripts.py         # 얼굴 추출 → 학습 → 변환까지 한 번에 실행하는 메인 스크립트
│  ├─ extract_wrapper.py    # 얼굴 추출 단계만 따로 실행하고 싶을 때
│  ├─ train_wrapper.py      # FaceSwap 모델 학습만 따로 실행
│  ├─ convert_wrapper.py    # 학습된 모델로 얼굴 변환(합성)만 수행
│  └─ base.py               # faceswap 실행 등 공통 유틸 함수
│
├─ DualDefense/             # 워터마킹 및 방어 모델 관련 스크립트
│  ├─ DualDefense_gan_fs160.py  # DualDefense GAN 전체 구조(인코더/디코더/디스크리미네이터)
│  ├─ encoder_fs.py         # 인코더 모듈
│  ├─ decoder_fs.py         # 디코더 모듈
│  ├─ discriminator.py      # 판별기 모듈
│  ├─ dataset160.py         # 데이터셋 로딩 및 전처리 코드
│  ├─ train.py              # CPU 환경용 학습 스크립트
│  ├─ train_gpu.py          # GPU 환경용 학습 스크립트
│  ├─ generate_encoded_only.py  # 전체 데이터셋에 인코딩(워터마크 삽입) 이미지 생성
│  ├─ visualize_pattern_only.py # 노이즈 패턴(Residual)만 시각화
│  ├─ test_fs.py            # 성능/강건성 평가 스크립트
│  └─ ...                   # 기타 보조 스크립트
│
└─ (추가 예정 디렉터리)     # 예: 실험 결과 정리, 분석 스크립트 등

시작하기

사전 준비

Python 3.8 이상 (3.10까지 권장)

pip (Python 패키지 관리자)

(선택) NVIDIA GPU + CUDA/cuDNN

DualDefense, FaceSwap 학습 속도를 위해 권장

설치

저장소 클론

git clone <이 저장소 주소>
cd JangTrio


가상환경 생성 및 활성화 (권장)

# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\activate

# Linux / macOS (bash/zsh)
python -m venv .venv
source .venv/bin/activate


필수 패키지 설치

pip install --upgrade pip
pip install -r requirements.txt

사용법
1. FaceSwap 파이프라인 (pipeline/)

FaceSwap 파이프라인은 크게 세 가지 단계입니다.

얼굴 추출 (extract)

모델 학습 (train)

얼굴 변환/합성 (convert)

여기서는 두 가지 방식으로 쓸 수 있습니다.

(A) FF_scripts.py 로 한 번에 추출~학습~변환까지 실행

(B) extract_wrapper.py, train_wrapper.py, convert_wrapper.py 를 단계별로 따로 실행

1-1. 전체 파이프라인 실행 – FF_scripts.py

예시 (사용자가 실제로 사용했던 형식을 기준으로):

cd pipeline

python FF_scripts.py \
  --a-frames E:/JangTrio/data/newdata/train_dataset_all_encoded/n000002 \
  --b-frames E:/JangTrio/data/archive/train/n000008 \
  --workspace E:/JangTrio/data/output \
  --iterations 10000 \
  --batch-size 8 \
  --resize 256 \
  --gpu 0


--a-frames : A(소스) 인물의 얼굴 프레임 디렉터리

--b-frames : B(타겟) 인물의 얼굴 프레임 디렉터리

--workspace : 학습 로그, 모델, 결과물이 저장될 작업 폴더

--iterations : 학습 반복 횟수

--batch-size : 배치 크기

--resize : 얼굴 이미지 리사이즈 크기

--gpu : 사용할 GPU 번호 (CPU만 쓰려면 옵션 없이 실행하거나 코드에 따라 다를 수 있음)

자세한 옵션은 다음으로 확인할 수 있습니다.

python FF_scripts.py -h

1-2. 단계별 실행

(1) 얼굴 추출 – extract_wrapper.py

cd pipeline

python extract_wrapper.py -h


위 명령으로 도움말을 먼저 확인한 뒤, 예를 들어:

python extract_wrapper.py \
  --input-dir "E:/JangTrio/data/raw_videos" \
  --output-dir "E:/JangTrio/data/faces" \
  --detector "yolov7-face"  # 사용 중이라면


원본 영상/이미지에서 얼굴을 잘라내어 faces/ 디렉터리에 저장

(2) 모델 학습 – train_wrapper.py

python train_wrapper.py -h


예시 형식:

python train_wrapper.py \
  --a-faces "E:/JangTrio/data/faces/A" \
  --b-faces "E:/JangTrio/data/faces/B" \
  --workspace "E:/JangTrio/data/output" \
  --iterations 10000


(3) 얼굴 변환/합성 – convert_wrapper.py

python convert_wrapper.py -h


예시 형식:

python convert_wrapper.py \
  --input-frames "E:/JangTrio/data/input_frames" \
  --output-dir "E:/JangTrio/data/converted" \
  --model-dir "E:/JangTrio/data/output/models"


정확한 옵션 이름/기본값은 각 스크립트에 정의된 argparse 기준입니다.
실제 사용할 때는 반드시 -h 로 인자 설명을 한 번씩 확인하고 실행하는 것을 추천합니다.

2. DualDefense 워터마킹 (DualDefense/)

DualDefense는 GAN 기반 워터마킹 모델로, 이미지에 메시지를 심고(인코더),
공격 후 이미지를 다시 넣어서 메시지를 복원(디코더)하는 구조입니다.

기본 워크플로우:

데이터셋 준비

모델 학습 (train_gpu.py 또는 train.py)

인코딩된 이미지 생성 (generate_encoded_only.py)

노이즈 패턴 시각화 (visualize_pattern_only.py)

성능/강건성 평가 (test_fs.py)

2-1. 데이터셋 준비

예시 구조:

dataset_root/
  person_0001/
    img_0001.png
    img_0002.png
    ...
  person_0002/
    img_0001.png
    ...


또는 딥페이크/리얼이 섞여 있는 구조 등, 실제 코드에서 dataset160.py가 기대하는 형식에 맞춰야 합니다.

2-2. 모델 학습 – train_gpu.py / train.py

GPU 환경에서 학습(예시 형식):

cd DualDefense

python train_gpu.py -h  # 먼저 옵션 확인


옵션을 확인한 뒤, 예를 들어:

python train_gpu.py \
  --data-root "E:/JangTrio/data/wm_dataset" \
  --epochs 50 \
  --batch-size 16 \
  --save-dir "runs/train/exp1"


--data-root : 학습에 사용할 이미지 루트 경로

--epochs : 학습 에폭 수

--batch-size : 배치 크기

--save-dir : 모델, 로그 저장 경로

CPU만 사용할 경우에는 train.py 를 사용하거나, train_gpu.py 안의 CUDA 관련 옵션을 끄는 식으로 조정합니다.

2-3. 인코딩된 이미지 생성 – generate_encoded_only.py

학습이 끝난 모델로 전체 데이터셋에 워터마크를 삽입하는 스크립트입니다.

python generate_encoded_only.py -h


옵션 확인 후, 예시 형식:

python generate_encoded_only.py \
  --data-root "E:/JangTrio/data/wm_dataset" \
  --checkpoint "runs/train/exp1/best.pth" \
  --output-root "E:/JangTrio/data/wm_dataset_encoded"

2-4. 노이즈 패턴 시각화 – visualize_pattern_only.py

워터마킹 또는 FaceSwap 결과에서 노이즈 residual만 추출해서 시각화합니다.

python visualize_pattern_only.py -h


예시 형식:

python visualize_pattern_only.py \
  --input-root "E:/JangTrio/data/wm_dataset_encoded" \
  --output-root "E:/JangTrio/data/wm_patterns"

2-5. 평가 – test_fs.py

공격/압축 등 적용 후에도 메시지가 얼마나 잘 복원되는지,
이미지 품질이 얼마나 유지되는지를 평가합니다.

python test_fs.py -h


예시 형식:

python test_fs.py \
  --data-root "E:/JangTrio/data/wm_eval" \
  --checkpoint "runs/train/exp1/best.pth"

테스트

현재까지는 개별 스크립트를 직접 실행하는 방식으로 동작을 확인합니다.

추후 pytest 기반으로 테스트 코드를 작성하면, 프로젝트 루트에서 다음처럼 실행할 수 있습니다.

pytest


tests/ 폴더를 만들고, test_*.py 파일에 단위 테스트를 작성하면 됩니다.

향후 계획

 FaceSwap + DualDefense 전체 파이프라인 자동화 스크립트 정리

 딥페이크 탐지/분류 모델 연동 (Real vs Fake 구분)

 다양한 공격(압축, 크롭, 노이즈, 리사이즈 등)에 대한 워터마크 강건성 평가 자동화

 실험 결과를 정리하는 노트북/스크립트 추가

 한글/영문 README 분리 또는 다국어 지원

<div align="left"><a href="#top">⬆ 맨 위로 이동</a></div> ```
