#pipeline/convert_wrapper.py
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .base import run_faceswap


def run_convert(
    input_dir: str | Path,
    output_dir: str | Path,
    model_dir: str | Path,
    *,
    writer: str = "ffmpeg",
    mask_type: str = "none",
    blur_size: int = 0,
    filter_gpus: Optional[str] = None,
) -> None:
    """
    Faceswap CONVERT 래퍼.

    Parameters
    ----------
    input_dir : str | Path
        변환할 프레임/이미지 폴더.
    output_dir : str | Path
        변환된 결과 이미지를 저장할 폴더.
    model_dir : str | Path
        학습된 모델이 들어있는 폴더 (-m).
    writer : str
        -w 옵션. 기본은 "ffmpeg" (영상), "opencv", "image" 등 faceswap 옵션 참고.
    mask_type : str
        -M 옵션. 기본 "none".
    blur_size : int
        -b 옵션. 가장자리 블러 크기. 0이면 블러 없음.
    filter_gpus : str | None
        CUDA_VISIBLE_DEVICES 값.
    """
    in_dir = Path(input_dir).resolve()
    out_dir = Path(output_dir).resolve()
    model_dir = Path(model_dir).resolve()

    out_dir.mkdir(parents=True, exist_ok=True)

    args = [
        "convert",
        "-i", str(in_dir),
        "-o", str(out_dir),
        "-m", str(model_dir),
        "-w", writer,
        "-M", mask_type,
    ]

    if blur_size > 0:
        args += ["-b", str(blur_size)]

    env_extra = {}
    if filter_gpus is not None:
        env_extra["CUDA_VISIBLE_DEVICES"] = filter_gpus

    run_faceswap(args, env_extra=env_extra)
