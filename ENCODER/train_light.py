# train_light.py
import os, glob, argparse, io, random
import numpy as np
from PIL import Image, ImageFilter
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from ENCDEC import WatermarkEncoder, WatermarkDecoder

# ===== GPU & reproducibility =====
def set_reproducible(seed: int = 42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)
# =================================

# ---------- utils ----------
def pil_to_tensor01(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr = np.transpose(arr, (2,0,1))
    return torch.from_numpy(arr)

def tensor01_to_pil(t: torch.Tensor) -> Image.Image:
    arr = (t.detach().clamp(0,1).cpu().numpy()*255).astype(np.uint8)
    arr = np.transpose(arr, (1,2,0))
    return Image.fromarray(arr)

def batch_psnr_avg_per_image(img: torch.Tensor, ref: torch.Tensor, eps: float = 1e-10) -> float:
    B = img.shape[0]
    mse_per = ((img - ref) ** 2).view(B, -1).mean(dim=1)
    psnr_per = 10.0 * torch.log10(1.0 / (mse_per + eps))
    return psnr_per.mean().item()

# ---------- dataset ----------
class ImageFolderDataset(Dataset):
    def __init__(self, root: str, size: int = 256, recursive: bool = False):
        p = Path(root)
        exts = {".png",".jpg",".jpeg",".bmp",".webp",".tif",".tiff"}
        if recursive:
            files = [f for f in p.rglob("*") if f.suffix.lower() in exts]
        else:
            files = [f for f in p.iterdir() if f.suffix.lower() in exts]
        self.paths = sorted([str(f) for f in files])
        self.size = size
        if not self.paths:
            raise FileNotFoundError(f"No images in {root} (found 0 files)")

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        p = self.paths[idx]
        img = Image.open(p).convert("RGB").resize((self.size, self.size), Image.BICUBIC)
        return pil_to_tensor01(img)

# ---------- noise ops ----------
def jpeg_rand(x: torch.Tensor, qmin=50, qmax=95) -> torch.Tensor:
    B = x.shape[0]; out = []
    for i in range(B):
        pil = tensor01_to_pil(x[i])
        q = random.randint(qmin, qmax)
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=q, optimize=True)
        buf.seek(0)
        out.append(pil_to_tensor01(Image.open(buf).convert("RGB")))
    return torch.stack(out, dim=0).to(x.device)

def jpeg_fixed(x: torch.Tensor, q: int = 75) -> torch.Tensor:
    B = x.shape[0]; out = []
    for i in range(B):
        pil = tensor01_to_pil(x[i])
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=int(q), optimize=True)
        buf.seek(0)
        out.append(pil_to_tensor01(Image.open(buf).convert("RGB")))
    return torch.stack(out, dim=0).to(x.device)

def resize_rand(x: torch.Tensor, smin=0.7, smax=1.0) -> torch.Tensor:
    B, _, H, W = x.shape; out=[]
    for i in range(B):
        s = random.uniform(smin, smax)
        nh, nw = max(8, int(H*s)), max(8, int(W*s))
        pil = tensor01_to_pil(x[i]).resize((nw, nh), Image.BICUBIC).resize((W, H), Image.BICUBIC)
        out.append(pil_to_tensor01(pil))
    return torch.stack(out, dim=0).to(x.device)

def blur_rand(x: torch.Tensor, smin=0.0, smax=1.2) -> torch.Tensor:
    B = x.shape[0]; out=[]
    for i in range(B):
        pil = tensor01_to_pil(x[i])
        sigma = random.uniform(smin, smax)
        if sigma > 0.01:
            pil = pil.filter(ImageFilter.GaussianBlur(radius=sigma))
        out.append(pil_to_tensor01(pil))
    return torch.stack(out, dim=0).to(x.device)

# 커리큘럼 노이즈(최소 1개 보장)
def noise_layer(x: torch.Tensor, epoch: int) -> torch.Tensor:
    ops = []
    if epoch <= 5:
        ops.append(lambda t: jpeg_rand(t, 80, 95))
    elif epoch <= 10:
        ops.append(lambda t: jpeg_rand(t, 70, 95))
        if random.random() < 0.4: ops.append(lambda t: resize_rand(t, 0.8, 1.0))
    else:
        if random.random() < 0.8: ops.append(lambda t: jpeg_rand(t, 50, 95))
        if random.random() < 0.5: ops.append(lambda t: resize_rand(t, 0.6, 1.0))
        if random.random() < 0.5: ops.append(lambda t: blur_rand(t, 0.0, 1.2))

    if len(ops) == 0:
        ops.append(lambda t: jpeg_rand(t, 85, 95))
    random.shuffle(ops)
    k = random.randint(1, len(ops))
    y = x
    for op in ops[:k]:
        y = op(y)
    return y

# ---------- train / eval ----------
def make_bits(B: int, K: int, device) -> torch.Tensor:
    return torch.randint(0, 2, (B, K), device=device).float()

def train_one_epoch(enc, dec, loader, opt, device, K, lambda_img, lambda_msg, epoch, grad_clip=None):
    enc.train(); dec.train()
    total_img = 0.0; total_msg = 0.0
    for x in tqdm(loader, desc=f"train", leave=False):
        x = x.to(device, non_blocking=True)
        m = make_bits(x.size(0), K, device)
        x_hat = enc(x, m)
        y = noise_layer(x_hat, epoch)
        logits = dec(y)

        loss_img = F.l1_loss(x_hat, x)
        loss_msg = F.binary_cross_entropy_with_logits(logits, m)
        loss = lambda_img*loss_img + lambda_msg*loss_msg

        opt.zero_grad()
        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(list(enc.parameters())+list(dec.parameters()), grad_clip)
        opt.step()

        total_img += loss_img.item() * x.size(0)
        total_msg += loss_msg.item() * x.size(0)
    n = len(loader.dataset)
    return total_img/n, total_msg/n

@torch.no_grad()
def evaluate(enc, dec, loader, device, K, q_eval: int, th: float):
    enc.eval(); dec.eval()
    total_ber=0.0; total_psnr=0.0; n=0
    for x in tqdm(loader, desc=f"val@Q{q_eval}", leave=False):
        x = x.to(device, non_blocking=True)
        m = make_bits(x.size(0), K, device)
        x_hat = enc(x, m)
        y = jpeg_fixed(x_hat, q=q_eval)
        logits = dec(y)
        probs = torch.sigmoid(logits)
        pred = (probs > th).float()
        ber = (pred != m).float().mean().item()
        psnr_avg = batch_psnr_avg_per_image(x_hat, x)
        total_ber  += ber * x.size(0)
        total_psnr += psnr_avg * x.size(0)
        n += x.size(0)
    return total_psnr/n, total_ber/n

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", required=True)
    ap.add_argument("--val_dir",   required=True)
    ap.add_argument("--out_dir",   default="outputs")
    ap.add_argument("--epochs",    type=int, default=30)
    ap.add_argument("--batch",     type=int, default=8)
    ap.add_argument("--size",      type=int, default=256)
    ap.add_argument("--bits",      type=int, default=64)
    ap.add_argument("--lr",        type=float, default=1e-4)
    ap.add_argument("--seed",      type=int, default=42)

    # 하이퍼 CLI
    ap.add_argument("--lambda_img", type=float, default=0.5)
    ap.add_argument("--lambda_msg", type=float, default=1.5)
    ap.add_argument("--q_eval",     type=int,   default=75)
    ap.add_argument("--th",         type=float, default=0.5)
    ap.add_argument("--grad_clip",  type=float, default=1.0)

    # Encoder 주파수/스케일 하이퍼
    ap.add_argument("--delta_init", type=float, default=0.10)
    ap.add_argument("--delta_min",  type=float, default=0.05)
    ap.add_argument("--delta_decay",type=float, default=0.002)
    ap.add_argument("--alpha",      type=float, default=0.6)   # 저주파 비중
    ap.add_argument("--beta",       type=float, default=0.4)   # 고주파 비중
    ap.add_argument("--lp_ksize",   type=int,   default=7)
    ap.add_argument("--lp_sigma",   type=float, default=2.0)
    ap.add_argument("--no_freqsplit", action="store_true", help="주파수 분리 비활성화")

    args = ap.parse_args()
    set_reproducible(args.seed)
    os.makedirs(os.path.join(args.out_dir, "ckpts"), exist_ok=True)

    # 데이터
    train_ds = ImageFolderDataset(args.train_dir, size=args.size)
    print("TRAIN DIR:", args.train_dir)
    print("train dataset size:", len(train_ds))
    print("sample files (first 50):")
    for i, p in enumerate(train_ds.paths[:50]):
        print(f"  {i:02d}: {p}")
    val_ds   = ImageFolderDataset(args.val_dir,   size=args.size)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,  num_workers=2, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False, num_workers=2, pin_memory=True)

    # 모델 (주파수 분리/αβ/δ 초기값 반영)
    enc = WatermarkEncoder(
        msg_bits=args.bits, base_ch=32, msg_injection="concat", residual=True,
        delta_scale=args.delta_init,
        freq_split=(not args.no_freqsplit),
        lp_ksize=args.lp_ksize, lp_sigma=args.lp_sigma,
        alpha=args.alpha, beta=args.beta
    ).to(DEVICE)
    dec = WatermarkDecoder(msg_bits=args.bits, base_ch=32, use_se=True).to(DEVICE)
    opt = torch.optim.AdamW(list(enc.parameters())+list(dec.parameters()), lr=args.lr)

    best_ber = 1.0
    for epoch in range(1, args.epochs+1):
        # δ 스케줄: 초반 세게 → 점점 줄이기
        enc.delta_scale = max(args.delta_min, args.delta_init - args.delta_decay * epoch)

        tr_img, tr_msg = train_one_epoch(
            enc, dec, train_dl, opt, DEVICE, args.bits,
            lambda_img=args.lambda_img, lambda_msg=args.lambda_msg,
            epoch=epoch, grad_clip=args.grad_clip
        )
        val_psnr, val_ber = evaluate(enc, dec, val_dl, DEVICE, args.bits, q_eval=args.q_eval, th=args.th)

        print(f"[{epoch:02d}] delta={enc.delta_scale:.3f} α={enc.alpha:.2f} β={enc.beta:.2f} | "
              f"train L_img={tr_img:.6f} L_msg={tr_msg:.4f} | val@Q{args.q_eval} PSNR={val_psnr:.2f}dB BER={val_ber:.4f}")

        ckpt = {"encoder": enc.state_dict(), "decoder": dec.state_dict(),
                "epoch": epoch, "best_ber": best_ber, "cfg": vars(args)}
        torch.save(ckpt, os.path.join(args.out_dir, "ckpts", f"epoch{epoch:02d}.pt"))
        if val_ber < best_ber:
            best_ber = val_ber
            torch.save(ckpt, os.path.join(args.out_dir, "ckpts", "best.pt"))
            print(f"  ↳ new best saved (BER={best_ber:.4f})")

    print("Done.")

if __name__ == "__main__":
    main()
