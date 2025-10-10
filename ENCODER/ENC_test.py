# smoke_test.py
# 간단 스모크 테스트: encoder + decoder forward/backward 실행 및 샘플 이미지 저장
import os
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np

# 경로가 project/src/models 구조라면 아래처럼 import
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from src.ENCDEC import WatermarkEncoder, WatermarkDecoder

def save_tensor_as_image(t: torch.Tensor, path: str):
    # t: [3,H,W] in [0,1]
    arr = (t.detach().clamp(0,1).cpu().numpy() * 255.0).astype(np.uint8)
    arr = np.transpose(arr, (1,2,0))
    Image.fromarray(arr).save(path)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    B = 4
    H = W = 256
    K = 64  # message bits

    # 모델 생성
    enc = WatermarkEncoder(msg_bits=K, base_ch=32, msg_injection="concat", residual=True).to(device)
    dec = WatermarkDecoder(msg_bits=K, base_ch=32, use_se=True).to(device)

    # Dummy input: random images in [0,1]
    x = torch.rand(B, 3, H, W, device=device)
    # Random binary messages (0/1)
    m = torch.randint(0, 2, (B, K), device=device).float()

    # Forward
    x_hat = enc(x, m)          # 스테고 이미지
    logits = dec(x_hat)        # 디코더 로짓

    # Loss: 이미지 L1 + BCE
    loss_img = F.l1_loss(x_hat, x)
    loss_msg = F.binary_cross_entropy_with_logits(logits, m)
    loss = loss_img + loss_msg

    print(f"loss_img: {loss_img.item():.6f}, loss_msg: {loss_msg.item():.6f}, total: {loss.item():.6f}")

    # Backprop (간단 체크)
    optimizer = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-4)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print("Backward + step done.")

    # 샘플 저장 (원본, 스테고)
    out_dir = "../smoke_outputs"
    os.makedirs(out_dir, exist_ok=True)
    for i in range(B):
        save_tensor_as_image(x[i], os.path.join(out_dir, f"orig_{i}.png"))
        save_tensor_as_image(x_hat[i], os.path.join(out_dir, f"stego_{i}.png"))
        # 디코더가 예측한 비트들 (확률)
        probs = torch.sigmoid(logits[i]).detach().cpu().numpy()
        # 첫 16 bit를 간단히 텍스트로 저장
        with open(os.path.join(out_dir, f"pred_{i}.txt"), "w") as f:
            f.write("gt:  " + "".join(str(int(b)) for b in m[i].long().cpu().numpy()[:64]) + "\n")
            f.write("pred: " + "".join(str(int(b)) for b in (probs[:64] > 0.5).astype(int)) + "\n")

    print("Saved sample images to", out_dir)

if __name__ == "__main__":
    main()
