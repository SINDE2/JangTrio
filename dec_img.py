    # decode_images.py
    import os, sys, glob, argparse
    import numpy as np
    from PIL import Image

    import torch
    import torch.nn.functional as F

    sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
    from src.ENCDEC import WatermarkDecoder

    def load_image(path, size=256):
        img = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
        arr = np.asarray(img).astype(np.float32) / 255.0
        arr = np.transpose(arr, (2,0,1))
        return torch.from_numpy(arr)

    def bits_to_str(bits):
        # 8비트 단위로 잘라 ASCII로 변환(읽기용). sha256 모드로 삽입했다면 직접 일치 비교를 권장.
        by = []
        for i in range(0, len(bits), 8):
            chunk = bits[i:i+8]
            if len(chunk) < 8: break
            val = 0
            for b in chunk:
                val = (val << 1) | b
            by.append(val)
        try:
            return bytes(by).decode("utf-8", errors="ignore")
        except:
            return ""

    def main():
        ap = argparse.ArgumentParser()
        ap.add_argument("--input_dir", required=True, help="스테고 이미지 폴더")
        ap.add_argument("--ckpt", required=True, help="학습된 디코더 체크포인트(.pt)")
        ap.add_argument("--bits", type=int, default=64)
        ap.add_argument("--size", type=int, default=256)
        ap.add_argument("--th", type=float, default=0.5, help="0/1 판정 임계값")
        ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        args = ap.parse_args()

        dec = WatermarkDecoder(msg_bits=args.bits, base_ch=32, use_se=True)
        state = torch.load(args.ckpt, map_location="cpu")
        dec.load_state_dict(state["decoder"] if "decoder" in state else state)
        dec.to(args.device).eval()

        paths = sorted(glob.glob(os.path.join(args.input_dir, "*.*")))
        if not paths:
            print("No images found:", args.input_dir); return

        with torch.no_grad():
            for p in paths:
                x = load_image(p, size=args.size).unsqueeze(0).to(args.device)
                logits = dec(x)
                probs = torch.sigmoid(logits)[0].detach().cpu().numpy()  # [K]
                bits = (probs > args.th).astype(int).tolist()
                # 보기 좋게 앞 64비트만 표기
                print(f"{os.path.basename(p)}")
                print("  probs[:8] =", [round(float(v),3) for v in probs[:8]])
                print("  bits[:32] =", bits[:32])
                # (옵션) ASCII 복원 시도
                text_guess = bits_to_str(bits)
                if text_guess:
                    print("  ascii_guess:", repr(text_guess))

    if __name__ == "__main__":
        main()
