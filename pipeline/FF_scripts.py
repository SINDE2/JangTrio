# Faceforensics_script.py
from __future__ import annotations

import argparse
from pathlib import Path

from .extract_wrapper import run_extract
from .train_wrapper import run_train
from .convert_wrapper import run_convert


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Faceswap EXTRACT → TRAIN → CONVERT 파이프라인 (JangTrio용)")

    parser.add_argument("--a-frames", type=str, required=True, help="소스(A) 인물 프레임 디렉토리 경로")
    parser.add_argument("--b-frames", type=str, required=True, help="타겟(B) 인물 프레임 디렉토리 경로 (여기에 A 얼굴을 덮어씀)")
    parser.add_argument("--workspace", type=str, default="data/faceswap_workspace",
                        help="faceswap 작업용 워크스페이스 루트 디렉토리 (기본: data/faceswap_workspace)")
    parser.add_argument("--iterations", type=int, default=100000,
                        help="트레이닝 iteration 수 (기본: 100000)")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="batch size (기본: 8)")
    parser.add_argument("--model-type", type=str, default="original",
                        help="faceswap 모델 타입 (-t 옵션, 기본: original)")
    parser.add_argument("--resize", type=int, default=256,
                        help="EXTRACT시 얼굴 이미지 크기 (-s 옵션, 기본: 256)")
    parser.add_argument("--gpu", type=str, default=None,
                        help="사용할 GPU 번호 (예: 0 또는 0,1). 지정 안 하면 faceswap 기본 설정 사용.")

    # ★ 새로 추가: 모델 디렉토리 직접 지정
    parser.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help="사용할 faceswap 학습 모델 디렉토리 "
             "(지정 안 하면 <workspace>/models/jang_model 사용)",
    )

    # ★ 새로 추가: 이미 추출해둔 얼굴 디렉토리 직접 지정 (only-convert 때 유용)
    parser.add_argument(
        "--a-extract",
        type=str,
        default=None,
        help="이미 EXTRACT된 A 얼굴 디렉토리 (지정 안 하면 <workspace>/extracted/A 사용)",
    )
    parser.add_argument(
        "--b-extract",
        type=str,
        default=None,
        help="이미 EXTRACT된 B 얼굴 디렉토리 (지정 안 하면 <workspace>/extracted/B 사용)",
    )

    # ★ 이전에 만든 옵션: convert만 실행할 때
    parser.add_argument(
        "--only-convert",
        action="store_true",
        help="이미 EXTRACT/TRAIN이 끝난 상태에서 CONVERT 단계만 실행할 때 사용",
    )

    parser.add_argument(
        "--mask-type",
        type=str,
        default="extended",  # ★ 기본값을 extended로 변경
        help="convert 단계에서 사용할 마스크 타입 "
             "(예: extended, components, none 등. 기본: extended)",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    workspace = Path(args.workspace).resolve()

    # 디렉토리 세팅
    a_frames = Path(args.a_frames).resolve()
    b_frames = Path(args.b_frames).resolve()

    # ★ A/B extract 디렉토리는 항상 정해 두기
    if args.a_extract is not None:
        a_extract = Path(args.a_extract).resolve()
    else:
        a_extract = workspace / "extracted" / "A"

    if args.b_extract is not None:
        b_extract = Path(args.b_extract).resolve()
    else:
        b_extract = workspace / "extracted" / "B"

    # ★ CLI에서 모델 디렉토리 지정 가능
    if args.model_dir is not None:
        model_dir = Path(args.model_dir).resolve()
    else:
        model_dir = workspace / "models" / "jang_model"

    convert_out = workspace / "converted"

    # ★ only-convert가 아닐 때만 EXTRACT + TRAIN 실행
    if not args.only_convert:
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
    else:
        print("=== [ONLY CONVERT 모드] EXTRACT/TRAIN 단계는 건너뜁니다 ===")
        print(f"사용할 모델 디렉토리: {model_dir}")
        print(f"사용할 A 추출 얼굴 디렉토리: {a_extract}")
        print(f"사용할 B 추출 얼굴 디렉토리: {b_extract}")

        # 선택: 안전하게 체크하고 싶으면 exists 검사 추가
        if not a_extract.exists():
            print(f"[경고] A 추출 디렉토리가 존재하지 않습니다: {a_extract}")
        if not b_extract.exists():
            print(f"[경고] B 추출 디렉토리가 존재하지 않습니다: {b_extract}")

    print("=== [3/3] CONVERT - A 프레임에 B 얼굴 합성 ===")
    run_convert(
        input_dir=a_frames, # 배경 프레임 선택 옵션(a_frames = a를 배경으로 b의 얼굴을 합성, 반대 동일)
        output_dir=convert_out,
        model_dir=model_dir,
        writer="opencv",
        mask_type=args.mask_type,  # 여기 그대로
        blur_size=0,
        filter_gpus=args.gpu,
    )

    print("=== 완료! ===")
    print(f"변환된 프레임/영상 출력 폴더: {convert_out}")


if __name__ == "__main__":
    main()
