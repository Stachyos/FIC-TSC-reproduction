"""InceptionTime architecture port from hfawaz/InceptionTime (GPL-3.0).

Original: https://github.com/hfawaz/InceptionTime/blob/master/classifiers/inception.py
The port retains six modules, 32 filters/branch, 40/20/10 kernels, bottleneck,
residual shortcuts every three modules, BN and global average pooling.
InceptionTime uses a single linear head. FICTSC replaces that head with the
two-layer MLP specified in the FIC-TSC paper's Appendix D (Eq. 29).
"""

import torch
from torch import nn


class InceptionModule(nn.Module):
    def __init__(self, channels, filters=32):
        super().__init__()
        self.bottleneck = nn.Conv1d(channels, 32, 1, bias=False) if channels > 1 else nn.Identity()
        inner = 32 if channels > 1 else channels
        self.branches = nn.ModuleList(
            [nn.Conv1d(inner, filters, k, padding="same", bias=False) for k in (40, 20, 10)]
        )
        self.pool = nn.Sequential(
            nn.MaxPool1d(3, 1, 1), nn.Conv1d(channels, filters, 1, bias=False)
        )
        self.output = nn.Sequential(nn.BatchNorm1d(filters * 4, eps=1e-3, momentum=0.01), nn.ReLU())

    def forward(self, x):
        z = self.bottleneck(x)
        return self.output(torch.cat([b(z) for b in self.branches] + [self.pool(x)], dim=1))


class InceptionTime(nn.Module):
    def __init__(self, channels, classes, depth=6, filters=32):
        super().__init__()
        if min(channels, classes, depth, filters) < 1:
            raise ValueError("channels, classes, depth and filters must be positive")
        self.blocks = nn.ModuleList()
        self.shortcuts = nn.ModuleDict()
        current = channels
        residual_channels = channels
        for i in range(depth):
            self.blocks.append(InceptionModule(current, filters))
            current = 4 * filters
            if i % 3 == 2:
                self.shortcuts[str(i)] = nn.Sequential(
                    nn.Conv1d(residual_channels, current, 1, bias=False),
                    nn.BatchNorm1d(current, eps=1e-3, momentum=0.01),
                )
                residual_channels = current
        self.head = nn.Linear(current, classes)
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward_features(self, x):
        residual = x
        for i, block in enumerate(self.blocks):
            x = block(x)
            if str(i) in self.shortcuts:
                x = torch.relu(x + self.shortcuts[str(i)](residual))
                residual = x
        return x

    def forward(self, x):
        return self.head(self.forward_features(x).mean(-1))


class FICTSC(InceptionTime):
    """ITime feature extractor followed by 128 -> 128 -> C in the Uni. model.

    Return logits for cross-entropy; probability averaging applies softmax only
    during evaluation. FIC itself acts on gradients in the training loop.
    """

    def __init__(self, channels, classes, depth=6, filters=32):
        super().__init__(channels, classes, depth=depth, filters=filters)
        features = self.head.in_features
        self.head = nn.Sequential(
            nn.Linear(features, features),
            nn.ReLU(),
            nn.Linear(features, classes),
        )
        for module in self.head.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
