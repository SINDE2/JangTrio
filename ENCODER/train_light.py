import os, sys, glob, argparse, io, random
from typing import Tuple
import numpy as np
from PIL import Image, ImageFilter

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# src/ 경로 추가
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from src.ENCDEC import WatermarkEncoder, WatermarkDecoder


# -----------------------------
# 유틸
# -----------------------------
def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def pil_to_tensor01(img: Image.Image) -> torch.Tensor:
    # PIL(RGB) -> torch.float32 [0,1], shape [3,H,W]
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr = np.transpose(arr, (2,0,1))
    return torch.from_numpy(arr)

def tensor01_to_pil(t: torch.Tensor) -> Image.Image:
    # t: [3,H,W] in [0,1]
    arr = (t.detach().clamp(0,1).cpu().numpy()*255).astype(np.uint8)
    arr = np.transpose(arr, (1,2,0))
    return Image.fromarray(arr)

def psnr(img: torch.Tensor, ref: torch.Tensor, eps: float=1e-8) -> float:
    # img/ref: [B,3,H,W] in [0,1]
    mse = torch.mean((img - ref) ** 2).item()
    if mse <= eps: return 99.0
    return 10.0 * np.log10(1.0 / mse)


# -----------------------------
# 데이터셋
# -----------------------------
class ImageFolderDataset(Dataset):
    def __init__(self, root: str, size: int = 256):
        self.paths = []
        for ext in ("*.png","*.jpg","*.jpeg","*.bmp","*.webp"):
            self.paths += glob.glob(os.path.join(root, ext))
        self.paths = sorted(self.paths)
        self.size = size
        if not self.paths:
            raise FileNotFoundError(f"No images in {root}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        p = self.paths[idx]
        img = Image.open(p).convert("RGB").resize((self.size, self.size), Image.BICUBIC)
        return pil_to_tensor01(img)  # [3,H,W] in [0,1]


# -----------------------------
# 간단 노이즈(공격) 함수들
# -----------------------------
def jpeg_compress_decompress(x: torch.Tensor, qmin=50, qmax=95) -> torch.Tensor:
    # x: [B,3,H,W] in [0,1]
    B = x.shape[0]
    out = []
    for i in range(B):
        pil = tensor01_to_pil(x[i])
        q = random.randint(qmin, qmax)
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=q, optimize=True)
        buf.seek(0)
        pil2 = Image.open(buf).convert("RGB")
        out.append(pil_to_tensor01(pil2))
    return torch.stack(out, dim=0).to(x.device)

def random_resize(x: torch.Tensor, scale_min=0.7, scale_max=1.0) -> torch.Tensor:
    # downscale 후 다시 원복
    B, C, H, W = x.shape
    out = []
    for i in range(B):
        s = random.uniform(scale_min, scale_max)
        new_h, new_w = max(8, int(H*s)), max(8, int(W*s))
        pil = tensor01_to_pil(x[i]).resize((new_w, new_h), Image.BICUBIC).resize((W, H), Image.BICUBIC)
        out.append(pil_to_tensor01(pil))
    return torch.stack(out, dim=0).to(x.device)

def random_blur(x: torch.Tensor, sigma_min=0.0, sigma_max=1.2) -> torch.Tensor:
    B = x.shape[0]
    out = []
    for i in range(B):
        pil = tensor01_to_pil(x[i])
        sigma = random.uniform(sigma_min, sigma_max)
        if sigma > 0.01:
            pil = pil.filter(ImageFilter.GaussianBlur(radius=sigma))
        out.append(pil_to_tensor01(pil))
    return torch.stack(out, dim=0).to(x.device)

def noise_layer(x: torch.Tensor) -> torch.Tensor:
    # 매 step 1~2개 랜덤 적용
    ops = []
    if random.random() < 0.8: ops.append(lambda t: jpeg_compress_decompress(t, 50, 95))
    if random.random() < 0.5: ops.append(lambda t: random_resize(t, 0.6, 1.0))
    if random.random() < 0.5: ops.append(lambda t: random_blur(t, 0.0, 1.2))
    y = x
    random.shuffle(ops)
    for op in ops[:random.randint(0, len(ops))]:
        y = op(y)
    return y


# -----------------------------
# 학습/검증
# -----------------------------
def make_bits(batch: int, K: int, device) -> torch.Tensor:
    return torch.randint(0, 2, (batch, K), device=device).float()

def train_one_epoch(enc, dec, loader, opt, device, K, lambda_img=1.0, lambda_msg=1.0):
    enc.train(); dec.train()
    total_img = 0.0; total_msg = 0.0
    for x in tqdm(loader, desc="train", leave=False):
        x = x.to(device)
        m = make_bits(x.size(0), K, device)        # [B,K]
        x_hat = enc(x, m)                           # stego
        y = noise_layer(x_hat)                      # 공격 적용
        logits = dec(y)                             # [B,K]

        loss_img = F.l1_loss(x_hat, x)
        loss_msg = F.binary_cross_entropy_with_logits(logits, m)
        loss = lambda_img*loss_img + lambda_msg*loss_msg

        opt.zero_grad()
        loss.backward()
        opt.step()

        total_img += loss_img.item() * x.size(0)
        total_msg += loss_msg.item() * x.size(0)

    n = len(loader.dataset)
    return total_img/n, total_msg/n

@torch.no_grad()
def evaluate(enc, dec, loader, device, K, th=0.5):
    enc.eval(); dec.eval()
    total_ber = 0.0; total_psnr = 0.0; count = 0
    for x in tqdm(loader, desc="val", leave=False):
        x = x.to(device)
        m = make_bits(x.size(0), K, device)
        x_hat = enc(x, m)
        y = jpeg_compress_decompress(x_hat, 50, 95)  # 검증은 JPEG만 고정으로
        logits = dec(y)
        probs = torch.sigmoid(logits)
        pred = (probs > th).float()
        ber = (pred != m).float().mean().item()
        total_ber += ber * x.size(0)
        total_psnr += psnr(x_hat, x) * x.size(0)
        count += x.size(0)
    return total_psnr / count, total_ber / count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", required=True)
    ap.add_argument("--val_dir", required=True)
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--bits", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(os.path.join(args.out_dir, "ckpts"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "samples"), exist_ok=True)

    # 데이터
    train_ds = ImageFolderDataset(args.train_dir, size=args.size)
    val_ds   = ImageFolderDataset(args.val_dir,   size=args.size)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False, num_workers=0)

    # 모델
    enc = WatermarkEncoder(msg_bits=args.bits, base_ch=32, msg_injection="concat", residual=True).to(args.device)
    dec = WatermarkDecoder(msg_bits=args.bits, base_ch=32, use_se=True).to(args.device)

    opt = torch.optim.AdamW(list(enc.parameters())+list(dec.parameters()), lr=args.lr)

    best_ber = 1.0
    for epoch in range(1, args.epochs+1):
        tr_img, tr_msg = train_one_epoch(enc, dec, train_dl, opt, args.device, args.bits)
        val_psnr, val_ber = evaluate(enc, dec, val_dl, args.device, args.bits)

        print(f"[{epoch:02d}] train L_img={tr_img:.4f} L_msg={tr_msg:.4f} | "
              f"val PSNR={val_psnr:.2f}dB BER={val_ber:.4f}")

        # 체크포인트 저장(매 epoch)
        ckpt_path = os.path.join(args.out_dir, "ckpts", f"epoch{epoch:02d}.pt")
        torch.save({"encoder": enc.state_dict(), "decoder": dec.state_dict()}, ckpt_path)

        # best 기준(최저 BER) 갱신 시 last.pt 갱신
        if val_ber < best_ber:
            best_ber = val_ber
            last_path = os.path.join(args.out_dir, "ckpts", "last.pt")
            torch.save({"encoder": enc.state_dict(), "decoder": dec.state_dict()}, last_path)
            print(f"  ↳ saved best -> {last_path} (BER={best_ber:.4f})")

    print("Done.")


if __name__ == "__main__":
    main()
