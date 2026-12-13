"""Checks for the portable study data, independent of the local results directory."""

import pytest

from experiments.records import save_json, sha256
from experiments.verify import check_manifest
from tsbench.cli import main


def test_verify_snapshot_offline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["study", "verify"]) == 0


def test_manifest_rejects_changes_and_unindexed_files(tmp_path):
    data = tmp_path / "table.csv"
    data.write_bytes(b"accuracy\n0.5\n")
    save_json(tmp_path / "sha256.json", {data.name: sha256(data)})
    assert check_manifest(tmp_path) == 1
    data.write_bytes(b"accuracy\n1.0\n")
    with pytest.raises(ValueError, match="table.csv"):
        check_manifest(tmp_path)
    (tmp_path / "extra.csv").touch()
    with pytest.raises(ValueError, match="extra.csv"):
        check_manifest(tmp_path)
