"""Keep the portable requirements in sync with the reference Windows wheels."""

import re

from tsbench import cli, environment


def test_full_lock_covers_all_direct_dependencies():
    paths = ["requirements.txt", "experiments/backbones/requirements.txt"]
    pinned = {}
    for line in (environment.ROOT / "requirements-cu130.lock").read_text().splitlines():
        if line.startswith(("#", "--")):
            continue
        assert re.fullmatch(r"[\w.-]+==[\w.+-]+ --hash=sha256:[a-f0-9]{64}", line)
        name, version = line.split()[0].split("==")
        assert name not in pinned
        pinned[name] = version
    for path in paths:
        for line in (environment.ROOT / path).read_text().splitlines():
            if not line or line.startswith(("#", "-r")):
                continue
            package, expected = line.split("==")
            assert pinned[package].split("+")[0] == expected
    assert "+cu" in pinned["torch"]


def test_doctor_reports_mismatches_and_missing_packages(tmp_path, monkeypatch, capsys):
    (tmp_path / ".python-version").write_text("3.13.9")
    (tmp_path / "requirements-cu130.lock").write_text("torch==2.11.0+cu130\nnumpy==2.4.4\n")
    monkeypatch.setattr(environment, "ROOT", tmp_path)
    monkeypatch.setattr(environment.platform, "system", lambda: "Windows")
    monkeypatch.setattr(environment.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(environment.platform, "python_version", lambda: "3.13.9")
    installed = {"torch": "2.11.0+cu130", "numpy": "2.4.4"}

    def version(name):
        if name not in installed:
            raise environment.PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(environment, "version", version)
    assert cli.main(["doctor", "--locked"]) == 0
    installed["torch"] = "2.11.0+cpu"
    del installed["numpy"]
    assert cli.main(["doctor", "--locked"]) == 1
    output = capsys.readouterr().out
    assert "found 2.11.0+cpu" in output and "found missing" in output
