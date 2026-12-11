# This code is based on the implementation of Wavelet Integrated CNNs for Noise-Robust Image Classification (WaveCNet). We acknowledge the authors for making their implementation publicly available, which serves as a reference for our code development.
import torch
import torch.nn as nn
import torch

from DWT_tool.DWT_IDWT_layer import *


class DWT1D(nn.Module):

    def __init__(self, wavename="haar"):
        super().__init__()
        self.dwt = DWT_1D(wavename=wavename)

    def forward(self, x):
        L, H = self.dwt(x)

        return L, H
    
class DWT2D(nn.Module):

    def __init__(self, wavename="haar"):
        super().__init__()
        self.dwt = DWT_2D(wavename=wavename)

    def forward(self, x):
        LL, LH, HL, HH = self.dwt(x)

        return LL, LH, HL, HH
    
class IDWT2D(nn.Module):

    def __init__(self, wavename="haar"):
        super().__init__()
        self.dwt = IDWT_2D(wavename=wavename)

    def forward(self, LL, LH, HL, HH):
        x = self.dwt(LL, LH, HL, HH)
        return x


