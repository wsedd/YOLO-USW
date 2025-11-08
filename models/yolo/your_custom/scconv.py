import torch
import torch.nn as nn
import torch.nn.functional as F

class SRU(nn.Module):
    """Spatial Reconstruction Unit: small separable convs to reduce spatial redundancy"""
    def __init__(self, in_ch, out_ch, reduction=2):
        super().__init__()
        mid = max(in_ch // reduction, 1)
        self.conv1 = nn.Conv2d(in_ch, mid, kernel_size=1, bias=False)
        self.dw = nn.Conv2d(mid, mid, kernel_size=3, padding=1, groups=mid, bias=False)
        self.conv2 = nn.Conv2d(mid, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU()

    def forward(self, x):
        y = self.conv1(x)
        y = self.dw(y)
        y = self.conv2(y)
        return self.act(self.bn(y))

class CRU(nn.Module):
    """Channel Reconstruction Unit: channel-wise transform to reduce redundancy"""
    def __init__(self, ch, expansion=1):
        super().__init__()
        hidden = max(ch // 4, 1)
        self.fc1 = nn.Conv2d(ch, hidden, kernel_size=1, bias=False)
        self.fc2 = nn.Conv2d(hidden, ch, kernel_size=1, bias=False)
        self.act = nn.ReLU()
        self.sig = nn.Sigmoid()

    def forward(self, x):
        s = x.mean(dim=(2,3), keepdim=True)
        s = self.act(self.fc1(s))
        s = self.sig(self.fc2(s))
        return x * s

class SCConv(nn.Module):
    """Combine SRU + CRU"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.sru = SRU(in_ch, out_ch)
        self.cru = CRU(out_ch)

    def forward(self, x):
        y = self.sru(x)
        y = self.cru(y)
        return y
