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
