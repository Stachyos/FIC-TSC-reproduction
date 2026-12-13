"""Fisher Information Constraint from FIC-TSC Eqs. (4)-(6), Algorithm 1.

The paper's empirical diagonal is the square of the gradient of the mean batch
loss. Its L1 norm is the global squared L2 gradient norm. After one backward
pass, scale the entire gradient by sqrt(epsilon / squared_norm) when the bound
is reached. This is neither a per-example Fisher estimate nor an extra loss.
"""

import math

import torch


def _squared_norm(gradients):
    # Accumulate in float64 so a large finite float32 gradient cannot overflow
    # merely while computing its squared norm. All standard models use one device.
    parts = [gradient.detach().to(torch.float64).square().sum() for gradient in gradients]
    if any(part.device != parts[0].device for part in parts):
        raise ValueError("FIC requires all gradients on the same device")
    return float(torch.stack(parts).sum().item())


@torch.no_grad()
def apply_fisher_constraint(parameters, epsilon=2.0):
    """Constrain the full parameter gradient in-place before optimizer.step().

    Missing gradients are ignored; zero gradients are unchanged. ``clipped``
    records the paper's ``S >= epsilon`` branch, including equality (scale=1).
    Norms in the returned diagnostics are measured from the actual gradients.
    """
    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("FIC epsilon must be finite and positive")
    gradients = [
        parameter.grad
        for parameter in parameters
        if parameter.requires_grad and parameter.grad is not None
    ]
    if any(gradient.is_sparse or gradient.is_complex() for gradient in gradients):
        raise ValueError("FIC requires dense real-valued gradients")
    before = _squared_norm(gradients) if gradients else 0.0
    if not math.isfinite(before):
        raise FloatingPointError("Non-finite global gradient norm in FIC")
    clipped = before >= epsilon
    scale = math.sqrt(epsilon / before) if clipped else 1.0
    if clipped:
        for gradient in gradients:
            gradient.mul_(scale)
    after = _squared_norm(gradients) if clipped else before
    return dict(
        squared_norm_before=before,
        squared_norm_after=after,
        norm_before=math.sqrt(before),
        norm_after=math.sqrt(after),
        scale=scale,
        clipped=clipped,
    )
