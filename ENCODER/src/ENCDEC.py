from typing import Literal, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from blocks import ConvBNAct, DownBlock, UpBlock, SEBlock, FiLM


# ============================================================
# 메시지 주입 유틸
# ============================================================
def broadcast_message(m: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """
    m: [B, K] (0/1)
    return: [B, K, H, W]  (브로드캐스트)
    """
    B, K = m.shape
    return m.view(B, K, 1, 1).expand(B, K, height, width)


# ============================================================
# 인코더 (HiDDeN 스타일)
# ============================================================
class WatermarkEncoder(nn.Module):
    """
    입력: 이미지 x [B,3,H,W], 메시지 m [B,K]
    출력: 스테고 이미지 x_hat [B,3,H,W]  (residual 방식: x + delta)
    """
    def __init__(
        self,
        msg_bits: int = 64,
        base_ch: int = 64,
        msg_injection: Literal["concat", "film"] = "concat",
        residual: bool = True,
    ):
        super().__init__()
        self.msg_bits = msg_bits
        self.msg_injection = msg_injection
        self.residual = residual

        # 입력 채널 결정 (concat이면 3+K, film이면 3)
        in_ch = 3 + msg_bits if msg_injection == "concat" else 3

        # U-Net Encoder
        self.stem = ConvBNAct(in_ch, base_ch)
        self.down1 = DownBlock(base_ch, base_ch * 2)     # 64 -> 128
        self.down2 = DownBlock(base_ch * 2, base_ch * 4) # 128 -> 256
        self.down3 = DownBlock(base_ch * 4, base_ch * 8) # 256 -> 512

        # Bottleneck
        self.bottleneck = nn.Sequential(
            ConvBNAct(base_ch * 8, base_ch * 8),
            ConvBNAct(base_ch * 8, base_ch * 8),
        )

        # U-Net Decoder
        self.up3 = UpBlock(base_ch * 8 + base_ch * 8, base_ch * 4)  # (bot+skip3) -> 256
        self.up2 = UpBlock(base_ch * 4 + base_ch * 4, base_ch * 2)  # -> 128
        self.up1 = UpBlock(base_ch * 2 + base_ch * 2, base_ch)      # -> 64

        # 출력 (delta 또는 직접 픽셀)
        self.out_conv = nn.Conv2d(base_ch, 3, kernel_size=1)
        self.tanh = nn.Tanh()

        # FiLM: 다운스택 각 단계에 적용 (선택)
        if msg_injection == "film":
            self.film0 = FiLM(msg_bits, base_ch)
            self.film1 = FiLM(msg_bits, base_ch * 2)
            self.film2 = FiLM(msg_bits, base_ch * 4)
            self.film3 = FiLM(msg_bits, base_ch * 8)
            self.film_bot = FiLM(msg_bits, base_ch * 8)

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """
        x: [B,3,H,W], m: [B,K]
        """
        if self.msg_injection == "concat":
            M = broadcast_message(m, x.shape[-2], x.shape[-1])  # [B,K,H,W]
            inp = torch.cat([x, M], dim=1)
        else:
            inp = x  # FiLM은 내부에서 적용

        # Encoder path
        e0 = self.stem(inp)                  # [B, C, H, W]
        if self.msg_injection == "film":
            e0 = self.film0(e0, m)

        d1, skip1 = self.down1(e0)          # [B, 2C, H/2, W/2]
        if self.msg_injection == "film":
            d1 = self.film1(d1, m)

        d2, skip2 = self.down2(d1)          # [B, 4C, H/4, W/4]
        if self.msg_injection == "film":
            d2 = self.film2(d2, m)

        d3, skip3 = self.down3(d2)          # [B, 8C, H/8, W/8]
        if self.msg_injection == "film":
            d3 = self.film3(d3, m)

        b = self.bottleneck(d3)             # [B, 8C, H/8, W/8]
        if self.msg_injection == "film":
            b = self.film_bot(b, m)

        # Decoder path
        u3 = self.up3(b, skip3)             # -> 4C
        u2 = self.up2(u3, skip2)            # -> 2C
        u1 = self.up1(u2, skip1)            # -> C

        delta = self.tanh(self.out_conv(u1))  # [-1,1] 스케일의 작은 변화 유도

        if self.residual:
            # 입력이 [0,1] 범위라면 delta의 크기를 줄이는 게 안정적
            # 예: delta_scale=0.01~0.1 사이로 시작(여기선 0.05)
            delta = 0.05 * delta
            x_hat = torch.clamp(x + delta, 0.0, 1.0)
        else:
            # 직접 픽셀 출력(선호하지 않음)
            x_hat = torch.clamp((delta + 1.0) / 2.0, 0.0, 1.0)

        return x_hat


# ============================================================
# 디코더 (CNN → GAP → FC → K비트)
# ============================================================
class WatermarkDecoder(nn.Module):
    """
    입력: (공격/노이즈 후) 이미지 y [B,3,H,W]
    출력: 메시지 로짓 m_hat [B,K]
    """
    def __init__(
        self,
        msg_bits: int = 64,
        base_ch: int = 64,
        use_se: bool = True,
        in_ch: int = 3,
    ):
        super().__init__()
        C = base_ch

        self.stage = nn.Sequential(
            ConvBNAct(in_ch, C),
            ConvBNAct(C, C),
            nn.MaxPool2d(2),  # /2
            ConvBNAct(C, 2 * C),
            ConvBNAct(2 * C, 2 * C),
            nn.MaxPool2d(2),  # /4
            ConvBNAct(2 * C, 4 * C),
            ConvBNAct(4 * C, 4 * C),
        )

        self.se = SEBlock(4 * C) if use_se else nn.Identity()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(4 * C, msg_bits)  # 로짓 출력

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        f = self.stage(y)
        f = self.se(f)
        g = self.gap(f).flatten(1)  # [B, 4C]
        logits = self.fc(g)         # [B, K]
        return logits  # BCEWithLogitsLoss에 바로 입력 가능
