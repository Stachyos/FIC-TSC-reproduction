"""CPU checks for the parameter search and paired comparisons."""

import math
import unittest

import torch
from torch import nn

from experiments.figures.flatness import BATCH_SIZE, RADII, measure, training_loss
from experiments.reports import flatness_rows


class TestFlatness(unittest.TestCase):
    def test_known_binary_maximum_and_restored_weights(self):
        # For one constant input, the largest logit gap is sqrt(2) * radius.
        model = nn.Linear(1, 2, bias=False).double()
        with torch.no_grad():
            model.weight.zero_()
        x = torch.ones(1, 1, dtype=torch.double)
        y = torch.zeros(1, dtype=torch.long)
        result = measure(model, x, y, seed=0)
        center = math.log(2)
        self.assertAlmostEqual(result["center_loss"], center)
        self.assertEqual([r["radius"] for r in result["search"]], list(RADII))
        for row in result["search"]:
            peak = math.log1p(math.exp(math.sqrt(2) * row["radius"]))
            self.assertAlmostEqual(row["peak_loss"], peak, places=12)
            self.assertAlmostEqual(row["relative_increase"], (peak - center) / (1 + center))
            self.assertTrue(0 <= row["halfway_increase"] <= row["relative_increase"])
        self.assertEqual(torch.count_nonzero(model.weight).item(), 0)

    def test_boundary_starts_escape_stationary_center_and_preserve_batchnorm(self):
        model = nn.Sequential(nn.BatchNorm1d(1), nn.Linear(1, 2, bias=False)).double()
        with torch.no_grad():
            model[1].weight.zero_()
        original = {}
        for name, value in model.state_dict().items():
            original[name] = value.clone()
        x = torch.ones(2, 1, dtype=torch.double)
        y = torch.tensor([0, 1])
        report = measure(model, x, y, seed=2)
        peaks = [entry["peak_loss"] for entry in report["search"]]
        self.assertGreater(peaks[0], report["center_loss"])
        self.assertEqual(peaks, sorted(peaks))
        self.assertEqual(report, measure(model, x, y, seed=2))
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, original[name]))

    def test_failed_search_restores_center(self):
        model = nn.Linear(1, 2, bias=False)
        center = model.weight.detach().clone()

        def fail_on_perturbation(module, inputs):
            if not torch.equal(module.weight, center):
                raise RuntimeError("interrupted")

        model.register_forward_pre_hook(fail_on_perturbation)
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            measure(model, torch.ones(1, 1), torch.tensor([0]), seed=0)
        self.assertTrue(torch.equal(model.weight, center))

    def test_short_last_batch_has_per_sample_weight(self):
        model = nn.Linear(1, 2).double()
        x = torch.linspace(0, 1, BATCH_SIZE + 1, dtype=torch.double).reshape(-1, 1)
        y = torch.zeros(len(x), dtype=torch.long)
        y[-1] = 1
        loss = training_loss(model, x, y, backward=True)
        expected = nn.functional.cross_entropy(model(x), y)
        direct = torch.autograd.grad(expected, tuple(model.parameters()))
        torch.testing.assert_close(loss, expected)
        for parameter, grad in zip(model.parameters(), direct):
            torch.testing.assert_close(parameter.grad, grad)

    def test_summary_pairs_by_seed_and_counts_strict_differences(self):
        members = []
        for seed, condition, midway, final in [
            (0, "fic", 0.5, 1.0),
            (1, "baseline", 3.0, 4.0),
            (0, "baseline", 1.0, 1.0),
            (1, "fic", 2.0, 10.0),
        ]:
            search = [dict(halfway_increase=midway, relative_increase=final)]
            members.append(dict(seed=seed, condition=condition, search=search))
        report = dict(
            evaluation=dict(steps=12, radii=[0.05]), datasets=dict(HB=dict(members=members))
        )
        base = [dict(member=0, sharpness_proxy=2), dict(member=1, sharpness_proxy=1)]
        fic = [dict(member=1, sharpness_proxy=2), dict(member=0, sharpness_proxy=1)]
        proxies = dict(HB=dict(baseline=dict(members=base), fic=dict(members=fic)))
        halfway, full = flatness_rows(report, proxies)
        self.assertEqual((halfway["steps"], halfway["fic_lower"]), (6, 2))
        self.assertEqual((full["steps"], full["fic_lower"]), (12, 0))
        self.assertEqual(full["baseline_mean"], 2.5)
        self.assertEqual(full["fic_mean"], 5.5)
        self.assertEqual(full["proxy_lower"], 1)
        self.assertEqual(full["agreement"], 1)
