import torch.nn as nn
import torch
from encoder_fs import ResNetUNet
from decoder_fs import Decoder
from df_model import DFModel
from discriminator import Discriminator

class DualDefense(nn.Module):
    def __init__(self, message_size, in_channels, device):
        super(DualDefense, self).__init__()
        self.encoder = ResNetUNet(message_size=message_size)
        self.decoder = Decoder(message_size=message_size)
        self.deepfake1 = DFModel()
        self.adv_model = Discriminator()
        self.device = device
        self.to(device)

    def encode(self, image, message):
        return self.encoder(image, message)

    def decode(self, image):
        return self.decoder(image)

    def adv(self, image):
        return self.adv_model(image)