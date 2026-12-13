"""FIC-TSC model checks use tiny CPU tensors and never train on datasets."""

import pytest
import torch
from torch import nn

from tsbench.models import FICTSC, InceptionTime, build_torch_model, canonical_model


@pytest.fixture(autouse=True)
def small_cpu_thread_pool():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_uni_architecture_matches_paper_backbone_and_two_layer_head():
    model = FICTSC(28, 2)
    assert len(model.blocks) == 6
    assert set(model.shortcuts) == {"2", "5"}
    assert [branch.kernel_size for branch in model.blocks[0].branches] == [(40,), (20,), (10,)]
    assert model.blocks[0].bottleneck.out_channels == 32
    assert [type(layer) for layer in model.head] == [nn.Linear, nn.ReLU, nn.Linear]
    assert [
        (layer.in_features, layer.out_features)
        for layer in model.head
        if isinstance(layer, nn.Linear)
    ] == [(128, 128), (128, 2)]
    assert all(
        torch.count_nonzero(layer.bias) == 0 for layer in model.head if isinstance(layer, nn.Linear)
    )


@pytest.mark.parametrize("channels,length,classes", [(1, 8, 6), (28, 50, 2)])
def test_fic_head_and_backbone_receive_finite_gradients(channels, length, classes):
    torch.manual_seed(41)
    model = FICTSC(channels, classes)
    inputs = torch.randn(3, channels, length)
    features = model.forward_features(inputs)
    assert features.shape == (3, 128, length)
    logits = model(inputs)
    assert logits.shape == (3, classes)
    nn.functional.cross_entropy(logits, torch.arange(3) % classes).backward()
    for parameter in (
        model.head[0].weight,
        model.head[2].weight,
        model.blocks[0].branches[0].weight,
    ):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0
    model.eval()
    with torch.no_grad():
        assert torch.allclose(model(inputs), model.head(model.forward_features(inputs).mean(-1)))


@pytest.mark.parametrize("name", ["fic_tsc", "fictsc", "fic", "FIC-TSC", "FIC_TSC"])
def test_model_registry_selects_fic_without_changing_baseline(name):
    assert canonical_model(name) == "fic_tsc"
    model = build_torch_model(name, 1, 3, 20, {"depth": 3, "filters": 4})
    assert isinstance(model, FICTSC)
    assert (model.head[0].in_features, model.head[0].out_features) == (16, 16)
    assert model.head[2].out_features == 3
    baseline = build_torch_model("itime", 1, 3, 20, {})
    assert type(baseline) is InceptionTime and isinstance(baseline.head, nn.Linear)


def test_same_seed_preserves_backbone_initialization_for_controlled_ablation():
    torch.manual_seed(9)
    original = InceptionTime(3, 4)
    torch.manual_seed(9)
    constrained = FICTSC(3, 4)
    for name, tensor in original.state_dict().items():
        if not name.startswith("head."):
            assert torch.equal(tensor, constrained.state_dict()[name]), name
