"""CPU/mocked checks only: these tests never allocate CUDA training tensors."""

import pytest
import torch

from tsbench import resources


def test_cpu_keeps_requested_batch_without_probing(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("CPU planning must not execute a training probe")

    monkeypatch.setattr(resources, "_measure_cuda_batch", forbidden)
    batch, metadata = resources.plan_batch_size(1, 286, 2, 64, "cpu")
    assert batch == 64
    assert metadata["policy"] == "cpu_no_probe"
    assert metadata["attempts"] == []


def test_sample_cap_and_invalid_settings():
    batch, metadata = resources.plan_batch_size(6, 100, 4, 64, "cpu", max_samples=12)
    assert batch == 12 and metadata["sample_count_cap"]
    assert not metadata["resource_reduction"]
    with pytest.raises(ValueError):
        resources.plan_batch_size(6, 100, 4, 1, "cpu")
    with pytest.raises(ValueError):
        resources.plan_batch_size(6, 100, 4, 64, "cpu", max_samples=1)


def _mock_cuda(monkeypatch, probe, free=10_000_000_000):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(resources, "_cuda_memory", lambda device: (free, 16_000_000_000))
    monkeypatch.setattr(resources, "_measure_cuda_batch", probe)


def test_oom_halves_physical_batch_and_records_semantics(monkeypatch):
    attempted = []

    def probe(channels, length, classes, batch, device):
        attempted.append(batch)
        if batch > 16:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return {"peak_increment_bytes": 2_000_000_000, "step_seconds": 0.1}

    _mock_cuda(monkeypatch, probe)
    batch, metadata = resources.plan_batch_size(1, 286, 2, 64, "cuda:0")
    assert attempted == [64, 32, 16]
    assert batch == 16 and metadata["resource_reduction"]
    assert not metadata["uses_gradient_accumulation"]
    assert "BatchNorm" in metadata["batchnorm_note"]
    assert [row["status"] for row in metadata["attempts"]] == [
        "out_of_memory",
        "out_of_memory",
        "fits_with_headroom",
    ]


def test_peak_under_hardware_limit_but_over_budget_still_reduces(monkeypatch):
    def probe(channels, length, classes, batch, device):
        return {"peak_increment_bytes": batch * 200_000_000, "step_seconds": 0.1}

    _mock_cuda(monkeypatch, probe)
    batch, metadata = resources.plan_batch_size(1, 100, 2, 64, "cuda")
    assert batch == 32
    assert metadata["attempts"][0]["status"] == "insufficient_headroom"


def test_long_sequence_conservative_first_probe(monkeypatch):
    attempted = []

    def probe(channels, length, classes, batch, device):
        attempted.append(batch)
        return {"peak_increment_bytes": 1_000_000_000, "step_seconds": 0.1}

    _mock_cuda(monkeypatch, probe)
    batch, metadata = resources.plan_batch_size(6, 17984, 5, 64, "cuda")
    assert attempted[0] < 64
    assert batch == attempted[0]
    assert metadata["resource_reduction"]


def test_minimum_batch_failure_and_unrelated_errors_propagate(monkeypatch):
    def oom(*args):
        raise torch.OutOfMemoryError("CUDA out of memory")

    _mock_cuda(monkeypatch, oom)
    with pytest.raises(resources.BatchPlanningError, match="physical batch of 2"):
        resources.plan_batch_size(1, 8, 2, 4, "cuda")

    def bug(*args):
        raise RuntimeError("unexpected layer mismatch")

    monkeypatch.setattr(resources, "_measure_cuda_batch", bug)
    with pytest.raises(RuntimeError, match="unexpected layer mismatch"):
        resources.plan_batch_size(1, 8, 2, 4, "cuda")


def test_unavailable_cuda_has_actionable_message(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(resources.BatchPlanningError, match="--device cpu"):
        resources.plan_batch_size(1, 8, 2, 4, "cuda")
