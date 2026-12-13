"""Forward-only Reversible Instance Normalization (RevIN) for classification.

RevIN (Kim et al., 2022b) normalizes each instance by subtracting its mean and
dividing by its standard deviation, then *denormalizes* the output.  In a
classification task the output is a single logits vector (not a sequence), so
only the normalization at the beginning is applied -- the paper calls this
``IN`` (Instance Normalization) and studies whether it helps.

Normalization is applied per channel over the time dimension:

    x_hat = (x - mean_T(x)) / (std_T(x) + eps)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class InstanceNorm(nn.Module):
    def __init__(self, eps: float = 1e-5, affine: bool = False):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(1))
            self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):  # x: (B, C, T)
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, unbiased=False)
        x = (x - mean) / (std + self.eps)
        if self.affine:
            x = x * self.weight + self.bias
        return x


class ModelWithInstanceNorm(nn.Module):
    """Prepend :class:`InstanceNorm` to an existing backbone model."""

    def __init__(self, backbone: nn.Module, eps: float = 1e-5):
        super().__init__()
        self.instance_norm = InstanceNorm(eps=eps)
        self.backbone = backbone

    def forward(self, x):
        return self.backbone(self.instance_norm(x))
