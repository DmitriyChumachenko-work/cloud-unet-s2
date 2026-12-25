"""A compact U-Net (Ronneberger et al., 2015) with batch norm and bilinear upsampling."""
import torch
from torch import nn
import torch.nn.functional as F


class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """``in_ch`` bands -> ``n_classes`` logits. ``base`` channels double at each of ``depth`` levels.
    Input height/width must be divisible by 2**depth."""

    def __init__(self, in_ch=4, n_classes=1, base=16, depth=4, dropout=0.1):
        super().__init__()
        chs = [base * 2 ** i for i in range(depth + 1)]
        self.inc = DoubleConv(in_ch, chs[0])
        self.down = nn.ModuleList(DoubleConv(chs[i], chs[i + 1]) for i in range(depth))
        self.up = nn.ModuleList(DoubleConv(chs[i + 1] + chs[i], chs[i]) for i in reversed(range(depth)))
        self.drop = nn.Dropout2d(dropout)
        self.head = nn.Conv2d(chs[0], n_classes, 1)
        self.depth, self.in_ch = depth, in_ch

    def forward(self, x):
        skips = [self.inc(x)]
        for d in self.down:
            skips.append(d(F.max_pool2d(skips[-1], 2)))
        x = self.drop(skips.pop())
        for u in self.up:
            s = skips.pop()
            x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
            x = u(torch.cat([x, s], 1))
        return self.head(x)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
