"""Checks for the portable study data, independent of the local results directory."""

from types import SimpleNamespace

import pytest

from experiments.records import save_json


def test_failed_export_leaves_target_available_for_retry(tmp_path, monkeypatch):
    from experiments import records

    target = tmp_path / "export"
    monkeypatch.setattr(records.reports, "build", lambda: None)

    def fail(path):
        path.mkdir()
        raise OSError("interrupted copy")

    monkeypatch.setattr(records, "write_snapshot", fail)
    with pytest.raises(OSError, match="interrupted copy"):
        records.export(target)
    assert not target.exists()
    monkeypatch.setattr(records, "write_snapshot", lambda path: path.mkdir())
    assert records.export(target) == 0
    assert target.is_dir()


@pytest.mark.parametrize("legacy", [True, False])
def test_both_pytorch_precision_apis(monkeypatch, legacy):
    from experiments.figures import sharpness

    conv = SimpleNamespace(fp32_precision="none")
    cudnn = SimpleNamespace(allow_tf32=True) if legacy else SimpleNamespace(conv=conv)
    matmul = SimpleNamespace(allow_tf32=True) if legacy else SimpleNamespace(fp32_precision="none")
    backends = SimpleNamespace(cudnn=cudnn, cuda=SimpleNamespace(matmul=matmul))
    monkeypatch.setattr(sharpness, "torch", SimpleNamespace(backends=backends))
    sharpness.configure_fp32()
    if legacy:
        assert not cudnn.allow_tf32 and not matmul.allow_tf32
    else:
        assert conv.fp32_precision == matmul.fp32_precision == "ieee"


def test_sam_summary_rejects_baseline_metrics(tmp_path):
    from experiments import reports

    save_json(tmp_path / "metrics.json", {"dataset": "Heartbeat", "fic_epsilon": None})
    with pytest.raises(ValueError, match="different experiment"):
        reports.score(tmp_path, "Heartbeat", None, sam=True)
