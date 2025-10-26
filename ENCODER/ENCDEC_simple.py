import torch
import torch.nn as nn
from blocks import ConvBNAct, DownBlock, UpBlock

class WatermarkEncoder(nn.Module):
    """
    아주 단순한 U-Net형 인코더.
    메시지 m을 채널로 concat해서 델타를 만들고 x에 더함.
    """
    def __init__(self, msg_bits=64, base_ch=32, delta_scale=0.15):
        super().__init__()
        self.msg_bits = msg_bits
        self.delta_scale = delta_scale

        self.stem  = ConvBNAct(3 + msg_bits, base_ch)
        self.down1 = DownBlock(base_ch, base_ch * 2)
        self.down2 = DownBlock(base_ch * 2, base_ch * 4)

        self.bottleneck = nn.Sequential(
            ConvBNAct(base_ch * 4, base_ch * 4),
            ConvBNAct(base_ch * 4, base_ch * 4),
        )

        self.up2 = UpBlock(base_ch * 4 + base_ch * 4, base_ch * 2)
        self.up1 = UpBlock(base_ch * 2 + base_ch * 2, base_ch)
        self.out_conv = nn.Conv2d(base_ch, 3, kernel_size=1)
        self.tanh = nn.Tanh()

    def forward(self, x, m):
        B, _, H, W = x.shape
        M = m.view(B, self.msg_bits, 1, 1).expand(B, self.msg_bits, H, W)
        x_in = torch.cat([x, M], dim=1)

        e0 = self.stem(x_in)
        d1, s1 = self.down1(e0)
        d2, s2 = self.down2(d1)
        b = self.bottleneck(d2)
        u2 = self.up2(b, s2)
        u1 = self.up1(u2, s1)

        delta = self.tanh(self.out_conv(u1)) * self.delta_scale
        x_hat = torch.clamp(x + delta, 0.0, 1.0)
        return x_hat


class WatermarkDecoder(nn.Module):
    """
    아주 단순한 CNN + GAP + FC 디코더.
    base_ch만 키워도 성능이 꽤 변함.
    """
    def __init__(self, msg_bits=64, base_ch=64):
        super().__init__()
        C = base_ch
        self.stage = nn.Sequential(
            ConvBNAct(3, C), nn.MaxPool2d(2),
            ConvBNAct(C, 2*C), nn.MaxPool2d(2),
            ConvBNAct(2*C, 4*C),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc  = nn.Linear(4*C, msg_bits)

    def forward(self, y):
        f = self.stage(y)
        g = self.gap(f).flatten(1)
        return self.fc(g)  # logits
