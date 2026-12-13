"""Generic training / evaluation loop used by the Section 3.2 analysis."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def train_one_epoch(model, loader, optimizer, device) -> float:
    model.train()
    total = correct = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = F.cross_entropy(logits, yb)
        loss.backward()
        optimizer.step()
        total += yb.size(0)
        correct += (logits.argmax(dim=1) == yb).sum().item()
    return correct / total if total else 0.0


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    total = correct = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        total += yb.size(0)
        correct += (logits.argmax(dim=1) == yb).sum().item()
    return correct / total if total else 0.0
