# pipeline/train_wrapper.py
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .base import run_faceswap


def run_train(
    model_dir: str | Path,
    training_data_A: str | Path,
    training_data_B: str | Path,
    *,
    model_type: str = "original",  # faceswap -t 옵션 (original, df, liae 등)
    batch_size: int = 16,
    iterations: Optional[int] = None,
    saver_interval: int = 10000,
    preview: bool = False,
    filter_gpus: Optional[str] = None,
) -> None:
    """
    Faceswap TRAIN 래퍼.

    Parameters
    ----------
    model_dir : str | Path
        모델(가중치)이 저장될 폴더.
    training_data_A : str | Path
        A 도메인 얼굴 이미지 폴더.
    training_data_B : str | Path
        B 도메인 얼굴 이미지 폴더.
    model_type : str
        faceswap -t 옵션. (original, df, liae 등)
    batch_size : int
        -bs 옵션.
    iterations : int | None
        -it 옵션. None이면 faceswap 기본 동작(무한 트레이닝 후 수동 종료).
    saver_interval : int
        --save-interval 옵션. 몇 iteration마다 저장할지.
    preview : bool
        --preview 플래그. True면 미리보기 창 띄움.
    filter_gpus : str | None
        CUDA_VISIBLE_DEVICES 값.
    """
    model_dir = Path(model_dir).resolve()
    model_dir.mkdir(parents=True, exist_ok=True)

    data_A = Path(training_data_A).resolve()
    data_B = Path(training_data_B).resolve()

    args = [
        "train",
        "-A", str(data_A),
        "-B", str(data_B),
        "-m", str(model_dir),
        "-t", model_type,
        "--batch-size", str(batch_size),
        "--save-interval", str(saver_interval),
    ]

    if iterations is not None:
        args += ["-it", str(iterations)]

    if preview:
        args.append("--preview")

    env_extra = {}
    if filter_gpus is not None:
        env_extra["CUDA_VISIBLE_DEVICES"] = filter_gpus

    run_faceswap(args, env_extra=env_extra)
