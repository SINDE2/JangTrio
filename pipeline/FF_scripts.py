# Faceforensics_script.py
from __future__ import annotations

import argparse
from pathlib import Path

from extract_wrapper import run_extract
from train_wrapper import run_train
from convert_wrapper import run_convert


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Faceswap EXTRACT -> TRAIN -> CONVERT 파이프라인 (JangTrio용)")

    parser.add_argument(
        "--stage",
        choices=["all", "extract", "train", "convert"],
        default="all",
        help="실행할 단계 선택 (기본: all)",
    )
    parser.add_argument("--a-frames", type=str, default=None, help="소스(A) 인물 프레임 디렉터리")
    parser.add_argument("--b-frames", type=str, default=None, help="타겟(B) 인물 프레임 디렉터리 (여기에 A 얼굴 적용)")
    parser.add_argument("--workspace", type=str, default="data/faceswap_workspace",
                        help="faceswap 작업용 워크스페이스 루트 디렉터리 (기본: data/faceswap_workspace)")
    parser.add_argument("--iterations", type=int, default=100000,
                        help="트레이닝 iteration 수 (기본: 100000)")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="batch size (기본: 8)")
    parser.add_argument("--model-type", type=str, default="original",
                        help="faceswap 모델 타입 (-t 옵션, 기본: original)")
    parser.add_argument("--resize", type=int, default=256,
                        help="EXTRACT 시 얼굴 이미지 크기 (-s 옵션, 기본: 256)")
    parser.add_argument("--gpu", type=str, default=None,
                        help="사용할 GPU 번호 (예: 0 또는 0,1). 지정 안 하면 faceswap 기본 설정 사용.")

    parser.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help="사용할 faceswap 학습 모델 디렉터리 "
             "(지정 안 하면 <workspace>/models/jang_model 사용)",
    )

    parser.add_argument(
        "--a-extract",
        type=str,
        default=None,
        help="이미 EXTRACT된 A 얼굴 디렉터리 (지정 안 하면 <workspace>/extracted/A 사용)",
    )
    parser.add_argument(
        "--b-extract",
        type=str,
        default=None,
        help="이미 EXTRACT된 B 얼굴 디렉터리 (지정 안 하면 <workspace>/extracted/B 사용)",
    )

    parser.add_argument(
        "--only-convert",
        action="store_true",
        help="(호환용) CONVERT 단계만 실행. --stage convert와 동일",
    )

    args = parser.parse_args()

    if args.only_convert:
        args.stage = "convert"

    if args.stage in {"all", "extract"}:
        if args.a_frames is None or args.b_frames is None:
            parser.error("--a-frames와 --b-frames 입력이 필요합니다 (stage=all/extract).")

    if args.stage == "convert" and args.b_frames is None:
        parser.error("--b-frames 입력이 필요합니다 (stage=convert).")

    return args


def main() -> None:
    args = parse_args()

    workspace = Path(args.workspace).resolve()
    stage = args.stage

    a_frames = Path(args.a_frames).resolve() if args.a_frames else None
    b_frames = Path(args.b_frames).resolve() if args.b_frames else None

    if args.a_extract is not None:
        a_extract = Path(args.a_extract).resolve()
    else:
        a_extract = workspace / "extracted" / "A"

    if args.b_extract is not None:
        b_extract = Path(args.b_extract).resolve()
    else:
        b_extract = workspace / "extracted" / "B"

    if args.model_dir is not None:
        model_dir = Path(args.model_dir).resolve()
    else:
        model_dir = workspace / "models" / "jang_model"

    convert_out = workspace / "converted"

    run_extract_stage = stage in {"all", "extract"}
    run_train_stage = stage in {"all", "train"}
    run_convert_stage = stage in {"all", "convert"}

    if run_extract_stage:
        label = "[1/3]" if stage == "all" else "[EXTRACT]"
        if a_frames is None or b_frames is None:
            raise SystemExit("--a-frames와 --b-frames를 지정해야 EXTRACT 단계를 실행할 수 있습니다.")
        print(f"=== {label} EXTRACT - A 인물 얼굴 추출 ===")
        run_extract(
            input_dir=a_frames,
            output_dir=a_extract,
            resize=args.resize,
            filter_gpus=args.gpu,
        )

        print(f"=== {label} EXTRACT - B 인물 얼굴 추출 ===")
        run_extract(
            input_dir=b_frames,
            output_dir=b_extract,
            resize=args.resize,
            filter_gpus=args.gpu,
        )
    else:
        print("=== EXTRACT 단계 건너뜀 ===")

    if run_train_stage:
        label = "[2/3]" if stage == "all" else "[TRAIN]"
        if not a_extract.exists() or not b_extract.exists():
            raise SystemExit("EXTRACT 결과 디렉토리가 없습니다. --a-extract/--b-extract로 지정하거나 먼저 추출하세요.")
        print(f"=== {label} TRAIN - 얼굴 변환 모델 학습 ===")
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
    else:
        print("=== TRAIN 단계 건너뜀 ===")

    if run_convert_stage:
        label = "[3/3]" if stage == "all" else "[CONVERT]"
        if b_frames is None:
            raise SystemExit("--b-frames를 지정해야 CONVERT 단계를 실행할 수 있습니다.")
        print(f"=== {label} CONVERT - B 프레임에 A 얼굴 합성 ===")
        run_convert(
            input_dir=b_frames,
            output_dir=convert_out,
            model_dir=model_dir,
            writer="opencv",
            mask_type="none",
            blur_size=0,
            filter_gpus=args.gpu,
        )
    else:
        print("=== CONVERT 단계 건너뜀 ===")

    print("=== 완료! ===")
    print(f"변환된 프레임/영상 출력 폴더: {convert_out}")


if __name__ == "__main__":
    main()
