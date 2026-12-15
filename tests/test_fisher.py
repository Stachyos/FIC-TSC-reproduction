"""Compare the binary Fisher formula with direct gradients for both labels."""

import unittest

import torch

from experiments.figures.fisher import measure
from experiments.figures.sharpness import load_member, load_training_data, open_run
from experiments.layout import REPO, condition_root
from tsbench.data import find_splits


class TestFisher(unittest.TestCase):
    def check_traces(self, model, inputs, labels):
        result = measure(model, inputs, labels)
        model_trace = empirical_trace = 0.0
        for sample, label in zip(inputs, labels):
            for index in range(2):
                log_prob = model(sample.unsqueeze(0)).log_softmax(dim=1)[0, index]
                gradients = torch.autograd.grad(-log_prob, tuple(model.parameters()))
                squared_norm = sum(g.square().sum().item() for g in gradients)
                model_trace += log_prob.exp().item() * squared_norm
                if label.item() == index:
                    empirical_trace += squared_norm
        for field, total in [("model_trace", model_trace), ("empirical_trace", empirical_trace)]:
            expected = total / len(labels)
            self.assertAlmostEqual(result[field], expected, delta=1e-9 * expected)
        self.assertLessEqual(result["mean_gradient_squared"], result["empirical_trace"])
        self.assertLess(result["gradient_relative_error"], 1e-9)

    def test_binary_classifier_with_short_last_batch(self):
        model = torch.nn.Linear(2, 2).double()
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[0.2, 0.4], [-0.5, 1.0]]))
            model.bias.zero_()
        inputs = torch.arange(18, dtype=torch.float64).reshape(9, 2) / 10
        self.check_traces(model, inputs, torch.arange(9) % 2)

    @unittest.skipUnless(find_splits(REPO / "data", "Heartbeat", "UEA"), "needs Heartbeat splits")
    def test_heartbeat_seed_zero_on_nine_training_examples(self):
        folder, record, config = open_run(condition_root("Heartbeat", 2))
        inputs, labels = load_training_data("Heartbeat", folder, config)
        model, epoch = load_member(folder / "member_0/best.pt", record, config, "cpu")
        self.assertEqual(epoch, 1500)
        self.check_traces(model.double(), inputs[:9].double(), labels[:9])
