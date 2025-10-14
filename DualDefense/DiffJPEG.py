import torch
import torch.nn as nn


def diff_round(x):
    """
    Differentiable rounding function
    """
    return torch.round(x) + (x - torch.round(x)) ** 3


def quality_to_factor(quality):
    """
    Calculate factor corresponding to quality
    """
    if quality < 50:
        quality = 5000. / quality
    else:
        quality = 200. - quality * 2
    return quality / 100.


class DiffJPEG(nn.Module):
    def __init__(self, height, width, differentiable=True, quality=80):
        '''
        Differentiable JPEG layer
        '''
        super(DiffJPEG, self).__init__()
        if differentiable:
            self.rounding = diff_round
        else:
            self.rounding = torch.round

        self.factor = quality_to_factor(quality)

        self.y_table = nn.Parameter(torch.tensor(
            [[16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
             [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
             [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
             [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]],
            dtype=torch.float32).reshape(1, 1, 8, 8), requires_grad=False)
        self.c_table = nn.Parameter(torch.tensor(
            [[17, 18, 24, 47, 99, 99, 99, 99], [18, 21, 26, 66, 99, 99, 99, 99],
             [24, 26, 56, 99, 99, 99, 99, 99], [47, 66, 99, 99, 99, 99, 99, 99],
             [99, 99, 99, 99, 99, 99, 99, 99], [99, 99, 99, 99, 99, 99, 99, 99],
             [99, 99, 99, 99, 99, 99, 99, 99], [99, 99, 99, 99, 99, 99, 99, 99]],
            dtype=torch.float32).reshape(1, 1, 8, 8), requires_grad=False)

        self.y_scale = nn.Parameter(self.get_q_table('y'), requires_grad=False)
        self.c_scale = nn.Parameter(self.get_q_table('c'), requires_grad=False)

        self.conv = nn.Conv2d(3, 3, 1, 1) # This is for YCbCr conversion, not used in the current version

    def get_q_table(self, comp):
        if comp == 'y':
            table = self.y_table
        elif comp == 'c':
            table = self.c_table
        else:
            raise ValueError("Component must be 'y' or 'c'")
        
        table = torch.floor((table * self.factor + 50) / 100)
        table[table == 0] = 1
        return table

    def ycbcr_to_rgb(self, image):
        # This is a simplified conversion, actual conversion is more complex
        # and better handled by libraries like kornia if needed.
        # This implementation assumes the input is already in a suitable format.
        return image # Placeholder

    def rgb_to_ycbcr(self, image):
        # This is a simplified conversion.
        matrix = torch.tensor(
            [[0.299, 0.587, 0.114],
             [-0.168736, -0.331264, 0.5],
             [0.5, -0.418688, -0.081312]],
            dtype=torch.float32, device=image.device).T
        shift = torch.tensor([0., 128., 128.], device=image.device)
        
        image = image.permute(0, 2, 3, 1)
        image = torch.tensordot(image, matrix, dims=1) + shift
        image = image.permute(0, 3, 1, 2)
        return image

    def forward(self, x):
        # This simplified version assumes input is RGB, converts to YCbCr,
        # performs quantization on Y channel only, and converts back.
        
        # In this simplified model, we will only process the Y channel
        # as a rough approximation of JPEG compression effect on luma.
        # We assume x is in [0, 255] range for conversion
        ycbcr = self.rgb_to_ycbcr(x * 255)
        y = ycbcr[:, 0:1, :, :]
        
        # DCT and Quantization simulation for Y channel
        # A full DCT is complex, so we'll simulate the main effect: quantization
        # on 8x8 blocks. Here, we'll apply quantization globally as an approximation.
        y = y - 128
        y = y / self.y_scale
        y = self.rounding(y)
        y = y * self.y_scale
        y = y + 128
        
        # Reconstruct image
        ycbcr[:, 0:1, :, :] = y
        
        # Convert back to RGB
        # Simplified inverse conversion
        matrix = torch.tensor(
            [[1., 0., 1.402],
             [1., -0.344136, -0.714136],
             [1., 1.772, 0.]],
            dtype=torch.float32, device=x.device).T

        shift = torch.tensor([0, 128, 128], device=x.device)
        ycbcr = ycbcr.permute(0, 2, 3, 1)
        ycbcr = ycbcr - shift
        rgb = torch.tensordot(ycbcr, matrix, dims=1)
        rgb = rgb.permute(0, 3, 1, 2)
        
        rgb = torch.clamp(rgb, 0, 255) / 255.0

        return rgb