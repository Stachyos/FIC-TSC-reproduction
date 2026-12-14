"""Small CPU checks for the FIC rule and one saved model."""

import unittest

import torch

from tsbench.fic import apply_fisher_constraint
from tsbench.models import FICTSC
from tsbench.storage import REPO


class TestFIC(unittest.TestCase):
    def test_global_gradient_bound(self):
        a, b = torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))
        (3 * a + 4 * b).backward()
        apply_fisher_constraint([a, b], epsilon=4.0)
        torch.testing.assert_close(torch.cat([a.grad, b.grad]), torch.tensor([1.2, 1.6]))

    def test_small_gradient_is_unchanged(self):
        p = torch.nn.Parameter(torch.zeros(1))
        (0.5 * p).backward()
        apply_fisher_constraint([p], epsilon=2.0)
        self.assertEqual(p.grad.item(), 0.5)

    @torch.inference_mode()
    def test_cbf_checkpoint(self):
        checkpoint = REPO / "results/main/runs/CBF/member_0/best.pt"
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = FICTSC(channels=1, classes=3).eval()
        model.load_state_dict(weights["model"])
        logits = model(torch.zeros(1, 1, 128))
        self.assertEqual(logits.shape, (1, 3))
        self.assertTrue(torch.isfinite(logits).all())
