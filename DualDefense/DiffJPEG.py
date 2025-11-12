import torch
import torch.nn as nn
import numpy as np

# ----------------------------------------------------------------
# DCT (Discrete Cosine Transform) 관련 함수들 (수정됨)
# ----------------------------------------------------------------

def dct_8x8(image):
    """
    8x8 2D-DCT
    """
    x = image - 128.0
    dct_matrix = get_dct_matrix().to(image.device)
    return torch.matmul(dct_matrix, x).matmul(dct_matrix.t())

def idct_8x8(image):
    """
    8x8 2D-IDCT
    """
    dct_matrix = get_dct_matrix().to(image.device)
    return torch.matmul(dct_matrix.t(), image).matmul(dct_matrix) + 128.0

@torch.no_grad()
def get_dct_matrix(dtype=torch.float32):
    """
    DCT-II matrix (size 8x8)
    """
    matrix = np.zeros((8, 8))
    for i in range(8):
        for j in range(8):
            if i == 0:
                matrix[i, j] = 1.0 / np.sqrt(8.0)
            else:
                matrix[i, j] = np.sqrt(2.0 / 8.0) * np.cos((j + 0.5) * np.pi * i / 8.0)
    return torch.tensor(matrix, dtype=dtype)

# ----------------------------------------------------------------
# 양자화(Quantization) 테이블
# ----------------------------------------------------------------

@torch.no_grad()
def get_q_table(quality=50, table_type='jpeg'):
    """
    JPEG Quantization Table (Luminance and Chrominance)
    """
    if table_type == 'jpeg':
        # Standard JPEG Luminance table
        Q_lum = torch.tensor([
            [16, 11, 10, 16, 24, 40, 51, 61],
            [12, 12, 14, 19, 26, 58, 60, 55],
            [14, 13, 16, 24, 40, 57, 69, 56],
            [14, 17, 22, 29, 51, 87, 80, 62],
            [18, 22, 37, 56, 68, 109, 103, 77],
            [24, 35, 55, 64, 81, 104, 113, 92],
            [49, 64, 78, 87, 103, 121, 120, 101],
            [72, 92, 95, 98, 112, 100, 103, 99]
        ], dtype=torch.float32)
        # Standard JPEG Chrominance table
        Q_chrom = torch.tensor([
            [17, 18, 24, 47, 99, 99, 99, 99],
            [18, 21, 26, 66, 99, 99, 99, 99],
            [24, 26, 56, 99, 99, 99, 99, 99],
            [47, 66, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99]
        ], dtype=torch.float32)
    else:
        # Simple flat table
        Q_lum = torch.ones((8, 8), dtype=torch.float32) * quality
        Q_chrom = torch.ones((8, 8), dtype=torch.float32) * quality

    # Quality scaling
    if quality < 50:
        S = 5000.0 / quality
    else:
        S = 200.0 - 2 * quality

    Q_lum = torch.floor((S * Q_lum + 50.0) / 100.0)
    Q_chrom = torch.floor((S * Q_chrom + 50.0) / 100.0)

    # Clamp to range [1, 255]
    Q_lum = torch.clamp(Q_lum, 1.0, 255.0)
    Q_chrom = torch.clamp(Q_chrom, 1.0, 255.0)

    return Q_lum, Q_chrom


# ----------------------------------------------------------------
# 미분 가능한 JPEG (DiffJPEG) 메인 클래스 (수정됨)
# ----------------------------------------------------------------

class DiffJPEG(nn.Module):
    def __init__(self, height, width, quality=50, differentiable=True):
        super(DiffJPEG, self).__init__()
        self.height = height
        self.width = width
        self.differentiable = differentiable

        # 1. 8x8 블록으로 나누기 위한 unfold 설정
        self.unfold = nn.Unfold(kernel_size=(8, 8), stride=(8, 8))
        # 2. 8x8 블록을 다시 이미지로 합치기 위한 fold 설정
        self.fold = nn.Fold(output_size=(height, width), kernel_size=(8, 8), stride=(8, 8))

        # 3. 양자화 테이블 (Luminance, Chrominance)
        q_lum, q_chrom = get_q_table(quality)
        self.register_buffer('q_lum', q_lum.reshape(1, 1, 8, 8))
        self.register_buffer('q_chrom', q_chrom.reshape(1, 1, 8, 8))

    def forward(self, x):
        # 0. 입력 이미지는 0~255 범위라고 가정 (ToTensor()는 0~1이므로 255 곱하기)
        # (test_fs.py는 이미 0~1이므로 255를 곱해줌)
        if x.max() <= 1.0:
            x = x * 255.0

        # 1. YCbCr 변환 (간단한 버전)
        y = 0.299 * x[:, 0:1, :, :] + 0.587 * x[:, 1:2, :, :] + 0.114 * x[:, 2:3, :, :]
        cb = -0.1687 * x[:, 0:1, :, :] - 0.3313 * x[:, 1:2, :, :] + 0.5 * x[:, 2:3, :, :] + 128.0
        cr = 0.5 * x[:, 0:1, :, :] - 0.4187 * x[:, 1:2, :, :] - 0.0813 * x[:, 2:3, :, :] + 128.0

        # 2. 8x8 블록으로 쪼개기 (Unfold)
        # y, cb, cr 각각 [B, 1, H, W] -> [B, 64, N] (N=블록 개수)
        y_blocks = self.unfold(y)
        cb_blocks = self.unfold(cb)
        cr_blocks = self.unfold(cr)

        # [B, 64, N] -> [B, N, 64] -> [B*N, 8, 8] (블록 단위로 DCT 적용하기 위함)
        B, Ck, N = y_blocks.shape
        y_blocks = y_blocks.permute(0, 2, 1).reshape(B * N, 8, 8)
        cb_blocks = cb_blocks.permute(0, 2, 1).reshape(B * N, 8, 8)
        cr_blocks = cr_blocks.permute(0, 2, 1).reshape(B * N, 8, 8)

        # 3. DCT
        y_dct = dct_8x8(y_blocks)
        cb_dct = dct_8x8(cb_blocks)
        cr_dct = dct_8x8(cr_blocks)

        # 4. 양자화 (Quantization)
        y_q = y_dct / self.q_lum
        cb_q = cb_dct / self.q_chrom
        cr_q = cr_dct / self.q_chrom

        # 5. Rounding (미분 가능/불가능)
        if self.differentiable:
            # 미분 가능한 soft rounding
            y_q = y_q + (torch.round(y_q) - y_q).detach()
            cb_q = cb_q + (torch.round(cb_q) - cb_q).detach()
            cr_q = cr_q + (torch.round(cr_q) - cr_q).detach()
        else:
            y_q = torch.round(y_q)
            cb_q = torch.round(cb_q)
            cr_q = torch.round(cr_q)

        # 6. 역양자화 (Dequantization)
        y_deq = y_q * self.q_lum
        cb_deq = cb_q * self.q_chrom
        cr_deq = cr_q * self.q_chrom

        # 7. Inverse DCT
        y_idct = idct_8x8(y_deq)
        cb_idct = idct_8x8(cb_deq)
        cr_idct = idct_8x8(cr_deq)

        # 8. 8x8 블록 다시 합치기 (Fold)
        # [B*N, 8, 8] -> [B, N, 64] -> [B, 64, N]
        y_blocks_recon = y_idct.reshape(B, N, 64).permute(0, 2, 1)
        cb_blocks_recon = cb_idct.reshape(B, N, 64).permute(0, 2, 1)
        cr_blocks_recon = cr_idct.reshape(B, N, 64).permute(0, 2, 1)

        # [B, 64, N] -> [B, 1, H, W] (Fold)
        y_recon = self.fold(y_blocks_recon)
        cb_recon = self.fold(cb_blocks_recon)
        cr_recon = self.fold(cr_blocks_recon)

        # 9. RGB 변환 (간단한 버전)
        r = y_recon + 1.402 * (cr_recon - 128.0)
        g = y_recon - 0.34414 * (cb_recon - 128.0) - 0.71414 * (cr_recon - 128.0)
        b = y_recon + 1.772 * (cb_recon - 128.0)

        recon_image = torch.cat([r, g, b], dim=1)

        # 10. 0~255 클램핑 및 0~1 스케일링
        recon_image = torch.clamp(recon_image, 0.0, 255.0)
        recon_image = recon_image / 255.0

        return recon_image