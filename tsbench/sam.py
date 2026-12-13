"""L2 SAM, Eqs. (2)-(3) and Algorithm 1 of Foret et al. (ICLR 2021).

https://arxiv.org/abs/2010.01412
Keep first-pass BN statistics as in the authors' get_sam_gradient implementation:
https://github.com/google-research/sam/blob/main/sam_jax/training_utils/flax_training.py
The caller computes the first backward pass and performs the optimizer step.
"""

import math

import torch


def sam_second_backward(model, optimizer, xb, yb, criterion, rho):
    if not math.isfinite(rho) or rho < 0:
        raise ValueError("SAM rho must be finite and nonnegative")
    parameters = [p for p in model.parameters() if p.grad is not None]
    norm = torch.stack([p.grad.detach().norm(2) for p in parameters]).norm(2)
    if not torch.isfinite(norm):
        raise FloatingPointError("Non-finite SAM first gradient")
    originals = [p.detach().clone() for p in parameters]
    bn_buffers = [
        (buffer, buffer.clone())
        for module in model.modules()
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
        for buffer in module.buffers(recurse=False)
    ]
    try:
        with torch.no_grad():
            for p in parameters:
                p.add_(p.grad * (rho / norm.clamp_min(1e-12)))
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(xb), yb)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite SAM second loss")
        loss.backward()
    finally:
        with torch.no_grad():
            for p, original in zip(parameters, originals):
                p.copy_(original)
            for buffer, original in bn_buffers:
                buffer.copy_(original)
