import torch
import torch.nn as nn
import torch.nn.functional as F

class UDAA(nn.Module):
    """
    Underwater Degradation Aware Attention (lightweight).
    Placed between last C2f-SCConv and SPPF in backbone (as requested).
    """
    def __init__(self, in_ch):
        super().__init__()
        # refine conv to fuse maps (input is concatenation of maps -> 3 channels expected)
        self.refine = nn.Conv2d(3, 1, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(1)

    def laplacian_map(self, x):
        kernel = torch.tensor([[0,-1,0],[-1,4,-1],[0,-1,0]], dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)
        kernel = kernel.repeat(x.shape[1],1,1,1)
        out = F.conv2d(x, kernel, stride=1, padding=1, groups=x.shape[1])
        out = out.abs().mean(dim=1, keepdim=True)
        return 1.0 - torch.sigmoid(out)

    def color_shift_map(self, x):
        if x.shape[1] >= 3:
            r,g,b = x[:,0:1], x[:,1:2], x[:,2:3]
            d1 = (r-g).abs()
            d2 = (r-b).abs()
            d3 = (g-b).abs()
            m = (d1 + d2 + d3) / 3.0
            return torch.sigmoid(m)
        else:
            return torch.zeros((x.shape[0],1,x.shape[2],x.shape[3]), device=x.device, dtype=x.dtype)

    def luminance_map(self, x):
        if x.shape[1] >= 3:
            lum = 0.2126*x[:,0:1] + 0.7152*x[:,1:2] + 0.0722*x[:,2:3]
            m = 1.0 - torch.sigmoid(lum)
            return m
        else:
            return torch.zeros((x.shape[0],1,x.shape[2],x.shape[3]), device=x.device, dtype=x.dtype)

    def forward(self, feat, img=None):
        """
        feat: feature map to be reweighted (B,C,H,W)
        img: original RGB image (B,3,H,W) scaled to [0,1]; if None, approximate from feat by channel mean
        """
        if img is None:
            img = feat.mean(dim=1, keepdim=True).repeat(1,3,1,1)
        x = torch.clamp(img, 0.0, 1.0)
        bmap = self.laplacian_map(x)
        cmap = self.color_shift_map(x)
        lmap = self.luminance_map(x)
        att = torch.cat([bmap, cmap, lmap], dim=1)
        att = torch.sigmoid(self.bn(self.refine(att)))
        return feat * att
