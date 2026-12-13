"""InceptionTime-style backbone + two-layer MLP classifier.

This is the network described in Appendix D of the paper (Eq. 29):

    X in R^{d x T} --f_feat--> X in R^{128 x T} --mean-pool--> R^{128}
                  --f_MLP--> Y in R^{C}

where ``f_feat`` follows Ismail Fawaz et al. (2020) and ``f_MLP`` replaces the
original single linear classifier with a two-layer MLP (128 -> 128 ReLU -> C).
With ``n_filters = 32`` each Inception module concatenates 4 branches of 32
channels, giving the 128 output channels quoted in the paper.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class InceptionModule(nn.Module):
    """One Inception module: 1x1 bottleneck + four parallel conv branches."""

    def __init__(self, in_channels: int, n_filters: int = 32):
        super().__init__()
        self.bottleneck = nn.Conv1d(in_channels, n_filters, kernel_size=1)
        self.branch1 = nn.Conv1d(n_filters, n_filters, kernel_size=1)
        self.branch3 = nn.Conv1d(n_filters, n_filters, kernel_size=3, padding=1)
        self.branch5 = nn.Conv1d(n_filters, n_filters, kernel_size=5, padding=2)
        self.branch7 = nn.Conv1d(n_filters, n_filters, kernel_size=7, padding=3)
        self.bn = nn.BatchNorm1d(n_filters * 4)
        self.act = nn.ReLU()

    def forward(self, x):
        x = self.bottleneck(x)
        b1 = self.branch1(x)
        b3 = self.branch3(x)
        b5 = self.branch5(x)
        b7 = self.branch7(x)
        x = torch.cat([b1, b3, b5, b7], dim=1)  # (B, 4*nf, T)
        return self.act(self.bn(x))


class InceptionBlock(nn.Module):
    """A stack of Inception modules with a residual shortcut (like ITime)."""

    def __init__(self, in_channels: int, n_filters: int = 32, n_modules: int = 3):
        super().__init__()
        out_channels = n_filters * 4
        self.inception_modules = nn.ModuleList(
            [
                InceptionModule(in_channels if i == 0 else out_channels, n_filters)
                for i in range(n_modules)
            ]
        )
        self.shortcut = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.act = nn.ReLU()

    def forward(self, x):
        shortcut = self.shortcut(x)
        for m in self.inception_modules:
            x = m(x)
        return self.act(x + shortcut)


class InceptionTime(nn.Module):
    """InceptionTime backbone followed by a global mean-pool and an MLP head."""

    def __init__(self, in_channels: int, n_classes: int, n_filters: int = 32, n_blocks: int = 3):
        super().__init__()
        out_channels = n_filters * 4  # 128
        blocks = []
        for i in range(n_blocks):
            blocks.append(InceptionBlock(in_channels if i == 0 else out_channels, n_filters))
        self.backbone = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.Linear(out_channels, 128),
            nn.ReLU(),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):  # x: (B, C, T)
        x = self.backbone(x)  # (B, 128, T)
        x = x.mean(dim=-1)  # (B, 128)  global mean pooling
        return self.classifier(x)  # (B, C)
