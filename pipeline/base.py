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
FACESWAP_ROOT = Path(__file__).resolve().parents[1] / "external" / "faceswap"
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

    # 기본 환경변수에 추가 env 적용
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)

    try:
        # 실시간 로그를 보기 위해 run 대신 Popen 사용
        proc = subprocess.Popen(
            cmd,
            cwd=str(FACESWAP_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            encoding="utf-8",  # ★ 추가
            errors="replace",  # ★ 추가(깨지는 문자 있으면 � 로 대체)
        )
    except OSError as e:
        raise FaceswapError(f"faceswap 실행 실패: {e}") from e

    output_lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        # faceswap 쪽 로그를 그대로 터미널에 뿌려줌
        print(f"[faceswap] {line}", end="")
        output_lines.append(line)

    proc.wait()

    if check and proc.returncode != 0:
        msg = (
            f"faceswap 실행 실패 (returncode={proc.returncode})\n"
            f"CMD: {' '.join(cmd)}\n"
            "OUTPUT:\n" + "".join(output_lines)
        )
        raise FaceswapError(msg)

    # subprocess.run 과 비슷한 형태로 반환
    return subprocess.CompletedProcess(
        cmd,
        proc.returncode,
        "".join(output_lines),
        "",
    )
