import pytest
import torch

from tsbench.models import InceptionTime, canonical_model


@pytest.mark.parametrize("channels,length", [(1, 8), (6, 100)])
def test_actual_inceptiontime_architecture_and_backward(channels, length):
    torch.set_num_threads(2)
    model = InceptionTime(channels, 4)
    assert len(model.blocks) == 6
    assert len(model.shortcuts) == 2
    assert model.head.in_features == 128
    logits = model(torch.randn(3, channels, length))
    assert logits.shape == (3, 4)
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 3])).backward()
    assert torch.isfinite(model.head.weight.grad).all()
    assert model.head.weight.grad.abs().sum() > 0


def test_registry_preserves_inceptiontime_and_rejects_unsupported_models():
    assert canonical_model("InceptionTime") == "itime"
    with pytest.raises(ValueError, match="Supported models"):
        canonical_model("other-model")
