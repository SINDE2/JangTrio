# Faceforensics_script.py
from __future__ import annotations

import argparse
from pathlib import Path

from pipeline.extract_wrapper import run_extract
from pipeline.train_wrapper import run_train
from pipeline.convert_wrapper import run_convert


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Faceswap EXTRACT → TRAIN → CONVERT 파이프라인 (JangTrio용)")

    parser.add_argument("--a-frames", type=str, required=True, help="소스(A) 인물 프레임 디렉토리 경로",)
    parser.add_argument("--b-frames", type=str, required=True, help="타겟(B) 인물 프레임 디렉토리 경로 (여기에 A 얼굴을 덮어씀)",)
    parser.add_argument("--workspace",type=str, default="data/faceswap_workspace", help="faceswap 작업용 워크스페이스 루트 디렉토리 (기본: data/faceswap_workspace)",)
    parser.add_argument("--iterations", type=int, default=100000, help="트레이닝 iteration 수 (기본: 100000)",)
    parser.add_argument("--batch-size", type=int, default=8, help="batch size (기본: 8)",)
    parser.add_argument("--model-type", type=str, default="original", help="faceswap 모델 타입 (-t 옵션, 기본: original)",)
    parser.add_argument("--resize", type=int, default=256, help="EXTRACT시 얼굴 이미지 크기 (-s 옵션, 기본: 256)",)
    parser.add_argument("--gpu", type=str, default=None, help="사용할 GPU 번호 (예: 0 또는 0,1). 지정 안 하면 faceswap 기본 설정 사용.",)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    workspace = Path(args.workspace).resolve()

    # 디렉토리 세팅
    a_frames = Path(args.a_frames).resolve()
    b_frames = Path(args.b_frames).resolve()

    a_extract = workspace / "extracted" / "A"
    b_extract = workspace / "extracted" / "B"
    model_dir = workspace / "models" / "jang_model"
    convert_out = workspace / "converted"

    print("=== [1/3] EXTRACT - A 인물 얼굴 추출 ===")
    run_extract(
        input_dir=a_frames,
        output_dir=a_extract,
        resize=args.resize,
        filter_gpus=args.gpu,
    )

    print("=== [1/3] EXTRACT - B 인물 얼굴 추출 ===")
    run_extract(
        input_dir=b_frames,
        output_dir=b_extract,
        resize=args.resize,
        filter_gpus=args.gpu,
    )

    print("=== [2/3] TRAIN - 얼굴 변환 모델 학습 ===")
    run_train(
        model_dir=model_dir,
        training_data_A=a_extract,
        training_data_B=b_extract,
        model_type=args.model_type,
        batch_size=args.batch_size,
        iterations=args.iterations,
        saver_interval=10000,
        preview=False,
        filter_gpus=args.gpu,
    )

    print("=== [3/3] CONVERT - B 프레임에 A 얼굴 합성 ===")
    run_convert(
        input_dir=b_frames,
        output_dir=convert_out,
        model_dir=model_dir,
        writer="ffmpeg",
        mask_type="none",
        blur_size=0,
        filter_gpus=args.gpu,
    )

    print("=== 완료! ===")
    print(f"변환된 프레임/영상 출력 폴더: {convert_out}")


if __name__ == "__main__":
    main()
