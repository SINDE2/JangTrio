# pipeline/base.py
from __future__ import annotations

import os
import sys
import subprocess
from pathlib import Path
from typing import Iterable, Mapping, Optional


# JangTrio/
#   external/
#     faceswap/
FACESWAP_ROOT = Path(__file__).resolve().parents[1].parent / "external" / "faceswap"
FACESWAP_ENTRY = FACESWAP_ROOT / "faceswap.py"


class FaceswapError(RuntimeError):
    """faceswap 실행 중 발생한 에러 래핑용 예외"""


def run_faceswap(
    args: Iterable[str],
    *,
    env_extra: Optional[Mapping[str, str]] = None,
    check: bool = True,
) -> subprocess.CompletedProcess:
    """
    faceswap.py 를 서브프로세스로 실행하는 공통 함수.

    args 예시: ["extract", "-i", "...", "-o", "..."]
    """
    if not FACESWAP_ENTRY.is_file():
        raise FaceswapError(
            f"faceswap.py 를 찾을 수 없습니다: {FACESWAP_ENTRY}\n"
            "external/faceswap 서브모듈이 제대로 받아졌는지 확인하세요."
        )

    cmd = [sys.executable, str(FACESWAP_ENTRY), *list(args)]

    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(FACESWAP_ROOT),
            env=env,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except OSError as e:
        raise FaceswapError(f"faceswap 실행 실패: {e}") from e

    if check and proc.returncode != 0:
        msg = (
            f"faceswap 실행 실패 (returncode={proc.returncode})\n"
            f"CMD: {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\n"
            f"STDERR:\n{proc.stderr}\n"
        )
        raise FaceswapError(msg)

    return proc
