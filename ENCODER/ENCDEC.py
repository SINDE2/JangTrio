# src/ENCDEC.py
from typing import Literal
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvBNAct, DownBlock, UpBlock, SEBlock, FiLM


def _gaussian2d(ksize: int, sigma: float, device=None, dtype=None) -> torch.Tensor:
    """Return (1,1,k,k) 2D Gaussian kernel normalized to 1."""
    ax = torch.arange(ksize, device=device, dtype=dtype) - (ksize - 1) / 2
    g1 = torch.exp(-(ax ** 2) / (2 * sigma * sigma))
    g1 = g1 / g1.sum()
    g2 = torch.outer(g1, g1)
    g2 = g2 / g2.sum()
    return g2.view(1, 1, ksize, ksize)


class WatermarkEncoder(nn.Module):
    """
    입력: x [B,3,H,W], m [B,K]
    출력: x_hat [B,3,H,W]
    옵션:
      - delta_scale: 워터마크 잔차 세기
      - freq_split=True → delta를 저주파/고주파로 분리해 α/β로 혼합
      - lp_ksize/lp_sigma: 저주파(가우시안) 파라미터
      - alpha/beta: 저주파/고주파 혼합 가중치
    """
    def __init__(
        self,
        msg_bits: int = 64,
        base_ch: int = 64,
        msg_injection: Literal["concat", "film"] = "concat",
        residual: bool = True,
        delta_scale: float = 0.08,
        freq_split: bool = True,
        lp_ksize: int = 7,
        lp_sigma: float = 2.0,
        alpha: float = 0.6,
        beta: float = 0.4,
    ):
        super().__init__()
        self.msg_bits = msg_bits
        self.msg_injection = msg_injection
        self.residual = residual
        self.delta_scale = delta_scale

        # 주파수 분리 하이퍼
        self.freq_split = freq_split
        self.lp_ksize = lp_ksize
        self.lp_sigma = lp_sigma
        self.alpha = alpha
        self.beta = beta
        # 가우시안 커널을 버퍼로 보관(디바이스 전환 자동 따라감)
        g2 = _gaussian2d(lp_ksize, lp_sigma)
        self.register_buffer("gauss2d", g2)  # [1,1,k,k]

        in_ch = 3 + msg_bits if msg_injection == "concat" else 3

        # U-Net
        self.stem  = ConvBNAct(in_ch, base_ch)
        self.down1 = DownBlock(base_ch, base_ch * 2)
        self.down2 = DownBlock(base_ch * 2, base_ch * 4)
        self.down3 = DownBlock(base_ch * 4, base_ch * 8)
        self.bottleneck = nn.Sequential(
            ConvBNAct(base_ch * 8, base_ch * 8),
            ConvBNAct(base_ch * 8, base_ch * 8),
        )
        self.up3 = UpBlock(base_ch * 8 + base_ch * 8, base_ch * 4)
        self.up2 = UpBlock(base_ch * 4 + base_ch * 4, base_ch * 2)
        self.up1 = UpBlock(base_ch * 2 + base_ch * 2, base_ch)
        self.out_conv = nn.Conv2d(base_ch, 3, 1)
        self.tanh = nn.Tanh()

        if msg_injection == "film":
            self.film0 = FiLM(msg_bits, base_ch)
            self.film1 = FiLM(msg_bits, base_ch * 2)
            self.film2 = FiLM(msg_bits, base_ch * 4)
            self.film3 = FiLM(msg_bits, base_ch * 8)
            self.film_bot = FiLM(msg_bits, base_ch * 8)

    def _lowpass(self, img: torch.Tensor) -> torch.Tensor:
        # img: [B,C,H,W]
        k = self.lp_ksize
        pad = k // 2
        C = img.size(1)
        kernel = self.gauss2d.expand(C, 1, k, k)  # [C,1,k,k]
        return F.conv2d(img, kernel, padding=pad, groups=C)

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        if self.msg_injection == "concat":
            B, _, H, W = x.shape
            M = m.view(B, self.msg_bits, 1, 1).expand(B, self.msg_bits, H, W)
            inp = torch.cat([x, M], dim=1)
        else:
            inp = x

        e0 = self.stem(inp)
        if self.msg_injection == "film": e0 = self.film0(e0, m)
        d1, s1 = self.down1(e0)
        if self.msg_injection == "film": d1 = self.film1(d1, m)
        d2, s2 = self.down2(d1)
        if self.msg_injection == "film": d2 = self.film2(d2, m)
        d3, s3 = self.down3(d2)
        if self.msg_injection == "film": d3 = self.film3(d3, m)
        b = self.bottleneck(d3)
        if self.msg_injection == "film": b = self.film_bot(b, m)

        u3 = self.up3(b, s3)
        u2 = self.up2(u3, s2)
        u1 = self.up1(u2, s1)

        # 기본 잔차
        delta_raw = self.tanh(self.out_conv(u1))

        # 주파수 분리 + 혼합
        if self.freq_split:
            delta_low  = self._lowpass(delta_raw)
            delta_high = delta_raw - delta_low
            delta_mix  = self.alpha * delta_low + self.beta * delta_high
            delta = delta_mix
        else:
            delta = delta_raw

        # 스케일링 + 합성
        delta = self.delta_scale * delta
        if self.residual:
            x_hat = torch.clamp(x + delta, 0.0, 1.0)
        else:
            x_hat = torch.clamp((delta + 1.0)/2.0, 0.0, 1.0)
        return x_hat


class WatermarkDecoder(nn.Module):
    def __init__(self, msg_bits: int = 64, base_ch: int = 64, use_se: bool = True, in_ch: int = 3):
        super().__init__()
        C = base_ch
        self.stage = nn.Sequential(
            ConvBNAct(in_ch, C), ConvBNAct(C, C), nn.MaxPool2d(2),
            ConvBNAct(C, 2*C),   ConvBNAct(2*C, 2*C), nn.MaxPool2d(2),
            ConvBNAct(2*C, 4*C), ConvBNAct(4*C, 4*C),
        )
        self.se  = SEBlock(4*C) if use_se else nn.Identity()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc  = nn.Linear(4*C, msg_bits)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        f = self.stage(y)
        f = self.se(f)
        g = self.gap(f).flatten(1)
        return self.fc(g)  # logits
