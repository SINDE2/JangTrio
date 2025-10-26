import os, glob, argparse
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from ENCDEC_simple import WatermarkEncoder, WatermarkDecoder

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

# ---------------- utils ----------------
def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr)

def batch_psnr(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-10) -> float:
    mse = ((x - y) ** 2).mean().item()
    return 10.0 * np.log10(1.0 / (mse + eps))

def make_bits(B: int, K: int, device) -> torch.Tensor:
    return torch.randint(0, 2, (B, K), device=device).float()

# ------------- dataset -----------------
class ImageFolderDataset(Dataset):
    def __init__(self, root: str, size: int = 256):
        self.paths = []
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.webp"):
            self.paths += glob.glob(os.path.join(root, ext))
        self.paths.sort()
        if not self.paths:
            raise FileNotFoundError(f"No images found in {root}")
        self.size = size

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = Image.open(self.paths[idx]).convert("RGB").resize((self.size, self.size), Image.BICUBIC)
        return pil_to_tensor(img)

# -------- SANITY(원인 분리) 유틸 --------
def make_easy_delta(x: torch.Tensor, m: torch.Tensor, alpha: float) -> torch.Tensor:
    """
    인코더를 우회하고, 사람이 만든 쉬운 워터마크를 델타로 생성.
    m 비트를 8x8 블록들의 밝기 +/-alpha로 그려넣는다.
    """
    B, C, H, W = x.shape
    K = m.shape[1]
    grid = int(np.ceil(np.sqrt(K)))
    bh = H // (grid + 1)
    bw = W // (grid + 1)

    delta = torch.zeros_like(x)
    bit_idx = 0
    for gy in range(grid):
        for gx in range(grid):
            if bit_idx >= K:
                break
            y0 = max(0, (gy + 1) * bh - 8); y1 = min(H, y0 + 8)
            x0 = max(0, (gx + 1) * bw - 8); x1 = min(W, x0 + 8)
            val = (m[:, bit_idx].view(B, 1, 1, 1) * 2 - 1) * alpha  # 0→-α, 1→+α
            delta[:, :, y0:y1, x0:x1] = val
            bit_idx += 1
    return torch.clamp(delta, -alpha, alpha)

# ------------- train / eval ------------
def train_epoch(enc, dec, dl, opt, K, lam_img, lam_msg, freeze_enc: bool,
                sanity: bool=False, sanity_alpha: float=0.20, fixed_msg: bool=False):
    """
    freeze_enc=True  : 디코더 선학습 단계(인코더 고정)
    sanity=True      : 인코더 우회(사람이 넣은 쉬운 델타로 디코더만 학습)
    """
    enc.train(not freeze_enc and not sanity); dec.train()
    last_limg = last_lmsg = 0.0

    fixed_m = None
    if fixed_msg:
        fixed_m = torch.randint(0, 2, (K,), device=DEVICE).float()

    for x in tqdm(dl, desc="train", leave=False):
        x = x.to(DEVICE)
        if fixed_m is None:
            m = torch.randint(0, 2, (x.size(0), K), device=DEVICE).float()
        else:
            m = fixed_m.view(1, K).expand(x.size(0), K).contiguous()

        if sanity:
            with torch.no_grad():
                delta = make_easy_delta(x, m, sanity_alpha)
                x_hat = torch.clamp(x + delta, 0.0, 1.0)
        else:
            if freeze_enc:
                with torch.no_grad():
                    x_hat = enc(x, m)
            else:
                x_hat = enc(x, m)

        logits = dec(x_hat)
        loss_img = F.l1_loss(x_hat, x)
        loss_msg = F.binary_cross_entropy_with_logits(logits, m)

        li = (0.0 if (freeze_enc or sanity) else lam_img) * loss_img
        lm = (lam_msg * (2.0 if freeze_enc else 1.0)) * loss_msg
        loss = li + lm

        opt.zero_grad()
        loss.backward()
        opt.step()

        last_limg = loss_img.item()
        last_lmsg = loss_msg.item()

    # 디코더 grad norm 리포트(학습이 전혀 안 되면 ~0에 수렴)
    with torch.no_grad():
        gn = 0.0
        for p in dec.parameters():
            if p.grad is not None:
                g = p.grad.data.norm(2).item()
                gn += g * g
        print(f"  grad_norm(dec) ≈ {(gn ** 0.5):.3e}")
    return last_limg, last_lmsg


@torch.no_grad()
def evaluate(enc, dec, dl, K):
    enc.eval(); dec.eval()
    psnr_sum = ber_sum = n = 0
    for x in dl:
        x = x.to(DEVICE)
        m = make_bits(x.size(0), K, DEVICE)
        x_hat = enc(x, m)
        logits = dec(x_hat)
        probs = torch.sigmoid(logits)
        pred = (probs > 0.5).float()

        ber = (pred != m).float().mean().item()
        psnr = batch_psnr(x_hat, x)
        psnr_sum += psnr * x.size(0)
        ber_sum  += ber * x.size(0)
        n += x.size(0)
    return psnr_sum / n, ber_sum / n

# ---------------- main -----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", required=True)
    ap.add_argument("--val_dir",   required=True)
    ap.add_argument("--epochs",    type=int, default=30)
    ap.add_argument("--batch",     type=int, default=4)
    ap.add_argument("--size",      type=int, default=256)
    ap.add_argument("--bits",      type=int, default=64)

    # 손실/세기 하이퍼
    ap.add_argument("--lambda_img",  type=float, default=0.05)
    ap.add_argument("--lambda_msg",  type=float, default=5.0)
    ap.add_argument("--delta_scale", type=float, default=0.15)

    # 옵티마/선학습
    ap.add_argument("--enc_lr", type=float, default=1e-4)
    ap.add_argument("--dec_lr", type=float, default=5e-4)
    ap.add_argument("--pretrain_dec", type=int, default=5,
                    help="초기 epoch 동안 encoder freeze, decoder만 학습")

    # SANITY 모드(원인 분리)
    ap.add_argument("--sanity", action="store_true",
                    help="인코더 우회: 쉬운 워터마크로 디코더만 학습")
    ap.add_argument("--sanity_alpha", type=float, default=0.20,
                    help="SANITY 델타 세기 (0~1)")
    ap.add_argument("--fixed_msg", action="store_true",
                    help="항상 같은 메시지로 학습(오버핏 확인)")

    args = ap.parse_args()

    # data
    tr_ds = ImageFolderDataset(args.train_dir, size=args.size)
    va_ds = ImageFolderDataset(args.val_dir,   size=args.size)
    tr_dl = DataLoader(tr_ds, batch_size=args.batch, shuffle=True)
    va_dl = DataLoader(va_ds, batch_size=args.batch, shuffle=False)

    # models
    enc = WatermarkEncoder(msg_bits=args.bits, base_ch=32, delta_scale=args.delta_scale).to(DEVICE)
    dec = WatermarkDecoder(msg_bits=args.bits, base_ch=64).to(DEVICE)

    # optimizer: 파라미터 그룹으로 LR 분리
    opt = torch.optim.Adam([
        {"params": enc.parameters(), "lr": args.enc_lr},
        {"params": dec.parameters(), "lr": args.dec_lr},
    ])

    best_ber = 1.0
    for epoch in range(1, args.epochs + 1):
        freeze_enc = (epoch <= args.pretrain_dec) and (not args.sanity)

        L_img, L_msg = train_epoch(
            enc, dec, tr_dl, opt, args.bits,
            args.lambda_img, args.lambda_msg, freeze_enc,
            sanity=args.sanity, sanity_alpha=args.sanity_alpha, fixed_msg=args.fixed_msg
        )

        psnr, ber = evaluate(enc, dec, va_dl, args.bits)
        tag = "(pretrain-dec) " if freeze_enc else ""
        tag = "(SANITY) " + tag if args.sanity else tag
        print(f"[{epoch:02d}] {tag}L_img={L_img:.4f} L_msg={L_msg:.4f} "
              f"PSNR={psnr:.2f}dB BER={ber:.4f}")

        if ber < best_ber and (not args.sanity):  # SANITY에선 체크포인트 저장 X
            best_ber = ber
            torch.save({"enc": enc.state_dict(), "dec": dec.state_dict()}, "best_simple.pt")
            print(f"  ↳ saved best (BER={best_ber:.4f})")

if __name__ == "__main__":
    main()
