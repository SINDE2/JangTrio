import os
import cv2
import numpy as np
import glob
from tqdm import tqdm
import tarfile

# =========================================================
# ★★★ 경로 설정 ★★★
# 1. [After] FaceSwap 결과 (얼굴 부분 노이즈가 변형된 사진)
PATH_AFTER = '/data/dohyeon/ada_0/faceswap_results/'

# 2. 결과 저장 폴더
OUTPUT_DIR = 'visual_pattern_distorted_only'
# =========================================================

def get_noise_residual(img):
    """
    이미지에서 '미세한 노이즈 패턴'만 추출해서 증폭시키는 함수
    원리: 원본 - 블러(뭉갠거) = 테두리와 노이즈만 남음
    """
    # 1. 노이즈 제거된 버전을 만듦 (Blur)
    img_blur = cv2.GaussianBlur(img, (5, 5), 0)

    # 2. 원본에서 뺌 (순수 노이즈와 엣지만 남음)
    residual = cv2.absdiff(img, img_blur)

    # 3. 잘 보이게 15배 증폭! (밝게 만듦)
    residual = cv2.multiply(residual, 15)

    # 4. 흑백으로 변환 (패턴을 더 잘 보기 위해)
    residual_gray = cv2.cvtColor(residual, cv2.COLOR_BGR2GRAY)

    # 5. 보기 좋게 컬러맵 적용 (BONE 테마 - 엑스레이 느낌)
    residual_color = cv2.applyColorMap(residual_gray, cv2.COLORMAP_BONE)

    return residual_color

def main():
    if not os.path.exists(PATH_AFTER):
        print(f"경로를 확인해주세요: {PATH_AFTER}")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # FaceSwap된 이미지 목록 가져오기
    print("이미지 스캔 중...")
    files_after = glob.glob(os.path.join(PATH_AFTER, '**', '*.jpg'), recursive=True) + \
                  glob.glob(os.path.join(PATH_AFTER, '**', '*.png'), recursive=True)

    # 전체 다 뽑기 (너무 많으면 files_after[:50] 처럼 개수 제한 하세요)
    target_files = files_after[:]
    print(f"총 {len(target_files)}장의 왜곡된 패턴 이미지를 생성합니다...")

    for file_path_after in tqdm(target_files):
        try:
            relative_path = os.path.relpath(file_path_after, PATH_AFTER)

            # 이미지 로드
            img_after = cv2.imread(file_path_after)
            if img_after is None: continue

            # 크기 통일 (160x160)
            img_after = cv2.resize(img_after, (160, 160))

            # ★★★ 핵심: 왜곡된 노이즈 패턴 추출 ★★★
            pattern_distorted = get_noise_residual(img_after)

            # --- 글자 쓰기 (강조) ---
            # 상단에 검은 박스 그리고 빨간 글씨로 제목 달기
            cv2.rectangle(pattern_distorted, (0,0), (160,25), (0,0,0), -1)
            cv2.putText(pattern_distorted, "Distorted Pattern", (5, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1) # 빨간색 글씨

            # 저장
            save_name = relative_path.replace('/', '_').replace('\\', '_')
            # 파일명 앞에 'distorted_' 붙여서 저장
            cv2.imwrite(os.path.join(OUTPUT_DIR, f"distorted_{save_name}"), pattern_distorted)

        except Exception as e:
            print(f"Error: {e}")

    # 압축
    print("\n압축 중...")
    output_tar = "visual_pattern_distorted_only.tar.gz"
    with tarfile.open(output_tar, "w:gz") as tar:
        tar.add(OUTPUT_DIR, arcname=OUTPUT_DIR)

    print(f"완료! '{output_tar}' 파일이 생성되었습니다.")

if __name__ == '__main__':
    main()