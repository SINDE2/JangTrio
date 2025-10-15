import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------
# 기본 Conv 블록
# -------------------------
class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x


# -------------------------
# SE 블록(선택)
# -------------------------
class SEBlock(nn.Module):
    def __init__(self, ch, r=16):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(ch, ch // r, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch // r, ch, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.avg(x)
        w = self.fc(w)
        return x * w


# -------------------------
# U-Net 다운/업 블록
# -------------------------
class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.body = nn.Sequential(
            ConvBNAct(in_ch, out_ch),
            ConvBNAct(out_ch, out_ch),
        )
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        y = self.body(x)
        return self.pool(y), y  # (downsampled, skip)


class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.body = nn.Sequential(
            ConvBNAct(in_ch, out_ch),
            ConvBNAct(out_ch, out_ch),
        )

    def forward(self, x, skip):
        x = self.up(x)
        # 패딩/크기 보정
        if x.shape[-2:] != skip.shape[-2:]:
            dh = skip.shape[-2] - x.shape[-2]
            dw = skip.shape[-1] - x.shape[-1]
            x = F.pad(x, (0, dw, 0, dh))
        x = torch.cat([x, skip], dim=1)
        return self.body(x)


# -------------------------
# FiLM(선택) : 메시지 조건부 정규화
# -------------------------
class FiLM(nn.Module):
    """
    메시지 벡터 m → (gamma, beta) 생성하여 feature에 채널-wise 적용.
    """
    def __init__(self, msg_bits: int, feat_ch: int, hidden: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(msg_bits, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 2 * feat_ch)
        )

    def forward(self, feat, m):  # feat: [B,C,H,W], m: [B,K] (0/1)
        params = self.mlp(m.float())  # [B, 2C]
        gamma, beta = params.chunk(2, dim=1)  # [B,C], [B,C]
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return feat * (1 + gamma) + beta  # 1+gamma로 안정화
