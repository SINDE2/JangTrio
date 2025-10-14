import os, glob, argparse, io, random
import numpy as np
from PIL import Image, ImageFilter

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from src.ENCDEC import WatermarkEncoder, WatermarkDecoder

# ==========================
# GPU & 재현성
# ==========================
def set_reproducible(seed: int = 42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

# ==========================
# 유틸
# ==========================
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

def batch_psnr_avg_per_image(img: torch.Tensor, ref: torch.Tensor, eps: float = 1e-10) -> float:
    """
    PSNR 평균을 '샘플별 PSNR 산술평균'으로 계산 (권장 방식).
    img/ref: [B,3,H,W] in [0,1]
    """
    B = img.shape[0]
    mse_per = ((img - ref) ** 2).view(B, -1).mean(dim=1)     # [B]
    psnr_per = 10.0 * torch.log10(1.0 / (mse_per + eps))     # [B]
    return psnr_per.mean().item()

# ==========================
# 데이터셋
# ==========================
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

# ==========================
# 노이즈(공격)
# ==========================
def jpeg_compress_decompress(x: torch.Tensor, qmin=50, qmax=95) -> torch.Tensor:
    """학습용 랜덤 JPEG(재현성보다 다양성)"""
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

def jpeg_compress_decompress_fixed(x: torch.Tensor, quality: int = 75) -> torch.Tensor:
    """검증용 고정 JPEG 품질(재현성 보장)"""
    B = x.shape[0]
    out = []
    for i in range(B):
        pil = tensor01_to_pil(x[i])
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=int(quality), optimize=True)
        buf.seek(0)
        pil2 = Image.open(buf).convert("RGB")
        out.append(pil_to_tensor01(pil2))
    return torch.stack(out, dim=0).to(x.device)

def random_resize(x: torch.Tensor, scale_min=0.7, scale_max=1.0) -> torch.Tensor:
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
    """학습용: 최소 1개 이상 노이즈 적용 보장"""
    candidates = []
    if random.random() < 0.8: candidates.append(lambda t: jpeg_compress_decompress(t, 50, 95))
    if random.random() < 0.5: candidates.append(lambda t: random_resize(t, 0.6, 1.0))
    if random.random() < 0.5: candidates.append(lambda t: random_blur(t, 0.0, 1.2))

    if len(candidates) == 0:  # 최소 1개 보장
        candidates.append(lambda t: jpeg_compress_decompress(t, 70, 95))

    random.shuffle(candidates)
    k = random.randint(1, len(candidates))  # 1~N개 적용
    y = x
    for op in candidates[:k]:
        y = op(y)
    return y

# ==========================
# 학습/검증
# ==========================
def make_bits(batch: int, K: int, device) -> torch.Tensor:
    return torch.randint(0, 2, (batch, K), device=device).float()

def train_one_epoch(enc, dec, loader, opt, device, K, lambda_img=1.0, lambda_msg=1.0):
    enc.train(); dec.train()
    total_img = 0.0; total_msg = 0.0
    for x in tqdm(loader, desc="train", leave=False):
        x = x.to(device, non_blocking=True)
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
def evaluate(enc, dec, loader, device, K, th=0.5, q_eval: int = 75):
    """검증: JPEG 품질 '고정' + PSNR 샘플 평균"""
    enc.eval(); dec.eval()
    total_ber = 0.0; total_psnr = 0.0; count = 0
    for x in tqdm(loader, desc="val", leave=False):
        x = x.to(device, non_blocking=True)
        m = make_bits(x.size(0), K, device)
        x_hat = enc(x, m)
        y = jpeg_compress_decompress_fixed(x_hat, quality=q_eval)  # 고정 품질
        logits = dec(y)
        probs = torch.sigmoid(logits)
        pred = (probs > th).float()

        ber = (pred != m).float().mean().item()
        psnr_avg = batch_psnr_avg_per_image(x_hat, x)

        total_ber  += ber  * x.size(0)
        total_psnr += psnr_avg * x.size(0)
        count      += x.size(0)
    return total_psnr / count, total_ber / count

# ==========================
# 메인
# ==========================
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
    ap.add_argument("--q_eval", type=int, default=75, help="검증용 JPEG 고정 품질(예: 95/75/50)")
    args = ap.parse_args()

    set_reproducible(args.seed)
    os.makedirs(os.path.join(args.out_dir, "ckpts"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "samples"), exist_ok=True)

    # 데이터
    train_ds = ImageFolderDataset(args.train_dir, size=args.size)
    val_ds   = ImageFolderDataset(args.val_dir,   size=args.size)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=2, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False,
                          num_workers=2, pin_memory=True)

    # 모델
    enc = WatermarkEncoder(msg_bits=args.bits, base_ch=32, msg_injection="concat", residual=True).to(DEVICE)
    dec = WatermarkDecoder(msg_bits=args.bits, base_ch=32, use_se=True).to(DEVICE)

    opt = torch.optim.AdamW(list(enc.parameters())+list(dec.parameters()), lr=args.lr)

    best_ber = 1.0
    for epoch in range(1, args.epochs+1):
        tr_img, tr_msg = train_one_epoch(enc, dec, train_dl, opt, DEVICE, args.bits)
        val_psnr, val_ber = evaluate(enc, dec, val_dl, DEVICE, args.bits, th=0.5, q_eval=args.q_eval)

        print(f"[{epoch:02d}] train L_img={tr_img:.4f} L_msg={tr_msg:.4f} | "
              f"val@Q{args.q_eval} PSNR={val_psnr:.2f}dB BER={val_ber:.4f}")

        # 체크포인트 저장(매 epoch)
        ckpt_path = os.path.join(args.out_dir, "ckpts", f"epoch{epoch:02d}.pt")
        torch.save({"encoder": enc.state_dict(), "decoder": dec.state_dict()}, ckpt_path)

        # best 기준(최저 BER) 갱신 시 best.pt 저장
        if val_ber < best_ber:
            best_ber = val_ber
            best_path = os.path.join(args.out_dir, "ckpts", "best.pt")
            torch.save({"encoder": enc.state_dict(), "decoder": dec.state_dict()}, best_path)
            print(f"  ↳ saved best -> {best_path} (BER={best_ber:.4f})")

    print("Done.")

if __name__ == "__main__":
    main()
