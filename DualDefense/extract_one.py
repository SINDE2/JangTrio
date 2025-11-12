import os
import shutil
from tqdm import tqdm 

# 원본 LFW 데이터셋 경로 (13,233장)
SOURCE_DIR = '/data/dohyeon/ada_0/lfw-deepfunneled/lfw-deepfunneled/'

# 5,749장의 대표 사진을 저장할 새 폴더 경로
TARGET_DIR = '/data/dohyeon/ada_0/lfw_one_per_person/'

os.makedirs(TARGET_DIR, exist_ok=True)
print(f"Scanning source: {SOURCE_DIR}")
print(f"Saving unique images to: {TARGET_DIR}")

try:
    # 5,749명의 인물 폴더 목록
    person_folders = os.listdir(SOURCE_DIR)
    copied_count = 0

    for person_name in tqdm(person_folders, desc="Processing people"):
        person_folder_path = os.path.join(SOURCE_DIR, person_name)

        # 폴더가 맞는지 확인
        if os.path.isdir(person_folder_path):
            # 폴더 내의 .jpg 파일 목록을 가져옴
            images = [f for f in os.listdir(person_folder_path) if f.lower().endswith('.jpg')]

            # 사진이 있다면
            if images:
                # 이름순 정렬 후 첫 번째 사진을 대표 사진으로 선택
                first_image = sorted(images)[0]
                source_image_path = os.path.join(person_folder_path, first_image)

                # TARGET_DIR로 복사
                target_image_path = os.path.join(TARGET_DIR, first_image)
                shutil.copy(source_image_path, target_image_path)
                copied_count += 1

    print(f"\nDone! Copied {copied_count} images (one per person) to: {TARGET_DIR}")

except Exception as e:
    print(f"\nAn error occurred: {e}")