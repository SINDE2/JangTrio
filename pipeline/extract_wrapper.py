# pipeline/extract_wrapper.py
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .base import run_faceswap   # ← 이 줄만 맞으면 됨


def run_extract(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    detector: str = "s3fd",
    aligner: str = "fan",
    resize: Optional[int] = None,
    mask_type: Optional[str] = None,
    filter_gpus: Optional[str] = None,
) -> None:
    in_dir = Path(input_dir).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    args = [
        "extract",
        "-i", str(in_dir),
        "-o", str(out_dir),
        "-D", detector,
        "-A", aligner,
    ]

    if mask_type and mask_type.lower() != "none":
        args += ["-M", mask_type]

    if resize is not None:
        args += ["-z", str(resize)]

    env_extra = {}
    if filter_gpus is not None:
        env_extra["CUDA_VISIBLE_DEVICES"] = filter_gpus

    run_faceswap(args, env_extra=env_extra)
