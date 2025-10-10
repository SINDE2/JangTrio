# embed_images.py
import os, sys, glob, argparse, hashlib
from typing import List
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from src.ENCDEC import WatermarkEncoder  # 디코더는 여기선 불필요

# ---------- 유틸 ----------
def load_image(path, size=256):
    img = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
    arr = np.asarray(img).astype(np.float32) / 255.0  # [H,W,3], [0,1]
    arr = np.transpose(arr, (2,0,1))                 # [3,H,W]
    return torch.from_numpy(arr)                     # torch.float32

def save_tensor_image(t: torch.Tensor, path: str):
    # t: [3,H,W], [0,1]
    arr = (t.detach().clamp(0,1).cpu().numpy() * 255.0).astype(np.uint8)
    arr = np.transpose(arr, (1,2,0))
    Image.fromarray(arr).save(path)

def text_to_bits_fixed(text: str, K: int, mode="raw") -> torch.Tensor:
    """
    문자열 -> K비트 텐서(0/1)
    mode="raw": UTF-8 바이트를 비트로 펴서 K에 맞춰 자르거나 0패딩
    mode="sha256": 고정길이 해시를 사용(메시지가 길어도 K로 압축)
    """
    if mode == "sha256":
        digest = hashlib.sha256(text.encode("utf-8")).digest()  # 32 bytes = 256 bits
        bits = []
        for b in digest:
            for i in range(8):
                bits.append((b >> (7-i)) & 1)
    else:
        b = text.encode("utf-8")
        bits = []
        for byte in b:
            for i in range(8):
                bits.append((byte >> (7-i)) & 1)
    # K로 맞추기
    if len(bits) >= K:
        bits = bits[:K]
    else:
        bits = bits + [0] * (K - len(bits))
    return torch.tensor(bits, dtype=torch.float32)  # [K]

# ---------- 메인 ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True, help="원본 이미지 폴더")
    ap.add_argument("--output_dir", default="outputs/embedded", help="스테고 이미지 저장 폴더")
    ap.add_argument("--ckpt", required=True, help="학습된 인코더 체크포인트(.pt)")
    ap.add_argument("--message", required=True, help="삽입할 문자열 (예: user_id=KUSJ2025)")
    ap.add_argument("--bits", type=int, default=64, help="메시지 비트 길이 K (64~128 권장)")
    ap.add_argument("--mode", choices=["raw","sha256"], default="raw", help="문자열 인코딩 방식")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 모델 로드
    enc = WatermarkEncoder(msg_bits=args.bits, base_ch=32, msg_injection="concat", residual=True)
    state = torch.load(args.ckpt, map_location="cpu")
    enc.load_state_dict(state["encoder"] if "encoder" in state else state)
    enc.to(args.device).eval()

    # 메시지 비트 준비
    m_bits = text_to_bits_fixed(args.message, args.bits, mode=args.mode).unsqueeze(0).to(args.device)  # [1,K]

    # 이미지 목록
    paths = sorted(glob.glob(os.path.join(args.input_dir, "*.*")))
    if not paths:
        print("No images found:", args.input_dir); return

    with torch.no_grad():
        for p in paths:
            x = load_image(p, size=args.size).unsqueeze(0).to(args.device)  # [1,3,H,W]
            x_hat = enc(x, m_bits)  # 같은 메시지를 모든 이미지에 삽입
            out_name = os.path.splitext(os.path.basename(p))[0] + "_stego.png"
            save_tensor_image(x_hat[0], os.path.join(args.output_dir, out_name))
            print("Embedded ->", out_name)

    print("Done. Saved to:", args.output_dir)

if __name__ == "__main__":
    main()
