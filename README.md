# JANGTRIO

**보이지 않는 워터마크로 디지털 미디어를 방어하고 추적하는 프로젝트**

---

## 📌 사용 기술 스택

<p>
  <img src="https://img.shields.io/badge/Markdown-000000.svg?style=flat&logo=Markdown&logoColor=white" />
  <img src="https://img.shields.io/badge/Python-3776AB.svg?style=flat&logo=Python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00.svg?style=flat&logo=TensorFlow&logoColor=white" />
  <img src="https://img.shields.io/badge/scikitlearn-F7931E.svg?style=flat&logo=scikit-learn&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-013243.svg?style=flat&logo=NumPy&logoColor=white" />
  <img src="https://img.shields.io/badge/tqdm-FFC107.svg?style=flat&logo=tqdm&logoColor=black" />
</p>

---

## 📚 목차

* [프로젝트 개요](#프로젝트-개요)
* [핵심 기능](#핵심-기능)
* [디렉터리 구조](#디렉터리-구조)
* [시작하기](#시작하기)

  * [사전 준비](#사전-준비)
  * [설치](#설치)
* [사용법](#사용법)

  * [FaceSwap 파이프라인](#1-faceswap-파이프라인)
  * [DualDefense 워터마킹](#2-dualdefense-워터마킹)
* [테스트](#테스트)
* [향후 계획](#향후-계획)

---

## 📘 프로젝트 개요

**JangTrio**는 딥페이크 환경에서 다음 세 가지 과정을 하나의 프로젝트에서 실험할 수 있도록 구성된 연구용 프레임워크입니다.

* **워터마킹 삽입**
* **노이즈 패턴 분석**
* **딥페이크 생성 및 변환 실험**

본 프로젝트의 목표는 다음과 같습니다:

* 딥페이크 영상·이미지에 **보이지 않는 워터마크를 삽입**
* 공격(압축, 크롭, 노이즈 등) 이후 **워터마크 복원 성능 평가**
* FaceSwap 파이프라인과 DualDefense 모델을 결합하여 **생성→조작→방어→분석** 전체 실험 흐름 구성

---

## 🚀 핵심 기능

| 기능          | 설명                                          |
| ----------- | ------------------------------------------- |
| ⚙️ 모듈형 아키텍처 | FaceSwap, DualDefense, 유틸리티 모듈을 독립적으로 운영 가능 |
| 📄 문서화      | README 기반 상세 설명 및 스크립트 단위 주석 제공             |
| 🎛 실험 최적화   | 다양한 파라미터 조정 및 실험 반복에 적합한 구조                 |
| 🧩 확장성      | 새로운 딥러닝 모델, 검출기, 데이터셋 추가 용이                 |
| 🔐 워터마킹 기능  | 공격 후에도 복원 가능한 강인한 워터마크 실험 지원                |
| 🖼 노이즈 시각화  | Residual noise 패턴 시각화 기능 제공                 |

---

## 📁 디렉터리 구조

```
JangTrio/
├─ README.md                 # 프로젝트 설명 문서
├─ requirements.txt          # 의존성 패키지 목록
├─ pipeline/                 # FaceSwap 파이프라인 모듈
│  ├─ FF_scripts.py          # 전체 파이프라인 자동 실행 스크립트
│  ├─ extract_wrapper.py     # 얼굴 추출 단계 실행
│  ├─ train_wrapper.py       # FaceSwap 모델 학습 단계
│  ├─ convert_wrapper.py     # 학습된 모델로 얼굴 변환
│  └─ base.py                # 공통 유틸리티
│
├─ DualDefense/              # 워터마킹 및 복원 모델
│  ├─ DualDefense_gan_fs160.py
│  ├─ encoder_fs.py
│  ├─ decoder_fs.py
│  ├─ discriminator.py
│  ├─ dataset160.py
│  ├─ train.py               # CPU 학습
│  ├─ train_gpu.py           # GPU 학습
│  ├─ generate_encoded_only.py
│  ├─ visualize_pattern_only.py
│  ├─ test_fs.py
│  └─ ...
```

---

## 🛠 시작하기

### ✔ 사전 준비

* Python **3.8 ~ 3.10** 권장
* pip 최신 버전
* (선택) **NVIDIA GPU + CUDA** 설치 시 학습 속도 극적 향상
* 선택 서브모듈:

  * FaceSwap 외부 모듈
  * 얼굴 검출 모델 (예: yolov7-face)

### ✔ 설치

#### 1) 저장소 클론

```bash
git clone <repository-url>
cd JangTrio
```

#### 2) 가상환경 설정

```bash
python -m venv .venv
# Windows
't .venv\\Scripts\\activate'
# Linux/macOS
source .venv/bin/activate
```

#### 3) 패키지 설치

```bash
pip install -r requirements.txt
```

---

## 🧪 사용법

# 1) FaceSwap 파이프라인

`pipeline/` 내부 스크립트를 활용하여 **얼굴 추출 → 학습 → 변환**을 수행합니다.

### 🔥 전체 실행 (FF_scripts.py)

```bash
cd pipeline
python FF_scripts.py \
  --a-frames <A_프레임_폴더> \
  --b-frames <B_프레임_폴더> \
  --workspace <워크스페이스> \
  --iterations 10000 \
  --batch-size 8 \
  --resize 256 \
  --gpu 0
```

### 📌 단계별 실행

#### 1) 얼굴 추출

```bash
python extract_wrapper.py --input-dir <raw> --output-dir <faces>
```

#### 2) 학습

```bash
python train_wrapper.py --a-faces <A> --b-faces <B> --workspace <out>
```

#### 3) 얼굴 변환

```bash
python convert_wrapper.py --input-frames <frames> --model-dir <model> --output-dir <out>
```

---

# 2) DualDefense 워터마킹

`DualDefense/` 내부 스크립트를 사용하여 **워터마크 삽입, 시각화, 복원, 평가**를 수행합니다.

### 🎯 모델 학습

```bash
cd DualDefense
python train_gpu.py \
  --data-root <dataset> \
  --epochs 50 \
  --batch-size 16 \
  --save-dir runs/train/exp1
```

### 🖼 인코딩된 이미지 생성

```bash
python generate_encoded_only.py --data-root <dataset> --checkpoint <ckpt> --output-root <encoded>
```

### 🔍 노이즈 시각화

```bash
python visualize_pattern_only.py --input-root <encoded> --output-root <patterns>
```

### 📏 워터마크 복원 성능 평가

```bash
python test_fs.py --data-root <evalset> --checkpoint <ckpt>
```

---

## 🧷 테스트

현재는 스크립트 기반 수동 테스트를 사용합니다.

pytest 기반 자동 테스트는 향후 추가 예정입니다.

---

## 🧭 향후 계획

* FaceSwap ↔ DualDefense 전체 파이프라인 자동화
* 다양한 공격에 대한 강인성 실험 확대
* 딥페이크 탐지 모델 연동
* 실험 결과 자동 분석 도구 제작
* 한글/영문 README 분리

---

[⬆ 맨 위로 이동](#jangtrio)
