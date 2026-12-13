"""Export a portable snapshot of the completed study without retraining."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from shutil import copyfile

from . import reports
from .layout import DATASETS, FIGURES, REPORTS, REPO, ROOT, RESULTS, checked_run, read_json

ARCHIVE = REPO / "experiment-records"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def table(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def save_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def copy_ensemble(src, dest, target, diagnostic):
    """Keep all test predictions and histories, plus the 40 diagnostic checkpoints."""
    cfg = read_json(src / "config.json")
    metrics = read_json(src / "metrics.json")
    record = read_json(src / "training_result.json")
    for name, digest in record["file_sha256"].items():
        if sha256(src / name) != digest:
            raise ValueError(f"Modified training artifact: {src / name}")
    dest.mkdir(parents=True)
    label = dest.relative_to(target).as_posix()
    cfg.update(data_dir="data", output_dir=label)
    metrics["output_dir"] = label
    dataset = read_json(src / "dataset.json")
    for key in ("train_file", "test_file"):
        dataset[key] = (REPO / dataset[key]).relative_to(REPO).as_posix()
    save_json(dest / "dataset.json", dataset)
    save_json(dest / "config.json", cfg)
    save_json(dest / "metrics.json", metrics)
    for filename in ("test_predictions.csv", "environment.json", "probabilities.npy"):
        copyfile(src / filename, dest / filename)
    if diagnostic:
        for filename in ("split_indices.npz", "subset_indices.npz", "normalizer.npz"):
            copyfile(src / filename, dest / filename)

    for seed in range(5):
        name = f"member_{seed}"
        folder = dest / name
        folder.mkdir()
        history = src / name / "history.csv"
        copyfile(history, folder / "history.csv")
        if diagnostic:
            import torch

            checkpoint = torch.load(src / name / "best.pt", map_location="cpu", weights_only=True)
            if checkpoint["epoch"] != 1500 or checkpoint["config"]["seed"] != seed:
                raise ValueError(f"Invalid checkpoint in {src / name}")
            # Keep the model tensors intact and omit machine-specific recovery paths.
            torch.save(
                dict(
                    model=checkpoint["model"],
                    config=dict(cfg, seed=seed),
                    epoch=1500,
                    selection_metric="final_epoch",
                    source_sha256=record["file_sha256"][f"{name}/best.pt"],
                ),
                folder / "final.pt",
            )
    return label


def copy_pair(src, dest):
    dest.mkdir(parents=True)
    copyfile(src / "protocol.json", dest / "protocol.json")
    comparison = table(src / "comparison.csv")
    for row in comparison:
        group = row["group"]
        folder = dest / group
        folder.mkdir()
        copyfile(src / row["predictions"], folder / "test_predictions.npz")
        row["predictions"] = f"{group}/test_predictions.npz"
        log = (src / group / "run.log").read_text(encoding="utf-8")
        log = log.replace(str(REPO), ".").replace(REPO.as_posix(), ".")
        (folder / "run.log").write_text(
            "\n".join(line.rstrip() for line in log.splitlines()) + "\n", encoding="utf-8", newline="\n"
        )
        command = read_json(src / group / "command.json")
        command[0] = "python"
        command = [arg.replace(str(REPO), ".").replace("\\", "/") for arg in command]
        save_json(folder / "command.json", command)
    save_table(dest / "comparison.csv", comparison)


def copy_diagnostics(target, paths):
    folder = target / "analysis"
    folder.mkdir()
    for name in (
        "fictsc-epsilon-ablation",
        "timesnet-fic-seed0",
        "patchtst-fic-seed0",
        "fictsc-sharpness-reduction",
        "fictsc-hw-loss-landscape",
    ):
        for ext in ("png", "svg"):
            copyfile(FIGURES / f"{name}.{ext}", folder / f"{name}.{ext}")
    sharp = read_json(FIGURES / "fictsc-sharpness-reduction.json")
    landscape = read_json(FIGURES / "fictsc-hw-loss-landscape.json")
    rows = []
    for code, dataset, _ in DATASETS:
        pair = sharp["datasets"][code]
        for method in ("baseline", "fic"):
            for member in pair[method]["members"]:
                src = Path(member["checkpoint"])
                checkpoint = Path(paths[src.parent.parent.as_posix()]) / src.parent.name / "final.pt"
                member["checkpoint"] = checkpoint.as_posix()
                if dataset == "Handwriting" and member["member"] == 0:
                    original = landscape[method]
                    if original["checkpoint_sha256"] != sha256(REPO / src):
                        raise ValueError("Handwriting landscape and source weights disagree")
                    original.update(
                        checkpoint=checkpoint.as_posix(), checkpoint_sha256=sha256(target / checkpoint)
                    )
        rows.append(
            dict(
                dataset=dataset,
                baseline=pair["baseline"]["mean_sharpness_proxy"],
                fic=pair["fic"]["mean_sharpness_proxy"],
                relative_reduction=pair["reduction"],
            )
        )
    save_table(target / "sharpness.csv", rows)
    save_json(folder / "fictsc-sharpness-reduction.json", sharp)
    save_json(folder / "fictsc-hw-loss-landscape.json", landscape)


def export(target):
    reports.build()
    target.mkdir(parents=True, exist_ok=False)
    paths = {}

    def collect(src):
        key = src.relative_to(REPO).as_posix()
        if key not in paths:
            cfg = read_json(src / "config.json")
            eps = cfg["fic_epsilon"]
            label = (
                "sam"
                if cfg.get("sam_rho") is not None
                else ("baseline" if eps is None else f"eps{eps:g}")
            )
            dest = target / "runs" / "ensembles" / cfg["dataset"] / label
            diagnostic = cfg["dataset"] in {d for _, d, _ in DATASETS} and label in ("baseline", "eps2")
            paths[key] = copy_ensemble(src, dest, target, diagnostic)
        return paths[key]

    for filename in ("fic_24.csv", "ablation.csv", "model_pairs.csv", "timings.csv"):
        rows = table(REPORTS / filename)
        for row in rows:
            dataset = row["dataset"]
            if filename == "fic_24.csv":
                row["output_dir"] = collect(REPO / row["output_dir"])
            elif filename == "ablation.csv":
                epsilon = int(row["epsilon"]) if row["epsilon"] else None
                src, _ = checked_run(REPO / row["source"], dataset, epsilon)
                row["source"] = collect(src)
            elif filename == "model_pairs.csv":
                dest = target / "runs" / "backbones" / row["model"] / dataset
                copy_pair(RESULTS / "tslib" / row["source"], dest)
                row["source"] = dest.relative_to(target).as_posix()
            else:
                row["output_dir"] = collect(REPO / row["output_dir"])
                timing = read_json(ROOT / row["timing_record"])
                timing["output_dir"] = row["output_dir"]
                dest = target / "runs" / "timing" / dataset
                dest.mkdir(parents=True, exist_ok=True)
                file = dest / (row["method"] + ".json")
                save_json(file, timing)
                row["timing_record"] = file.relative_to(target).as_posix()
        save_table(target / filename, rows)
    copyfile(REPORTS / "sam_fic_eps2.csv", target / "sam_fic_eps2.csv")
    copy_diagnostics(target, paths)
    (target / ".gitignore").write_text(
        "!runs/**/*.pt\n!runs/**/*.npz\n!runs/**/*.npy\n", encoding="utf-8"
    )
    (target / ".gitattributes").write_text(
        "runs/** -text\nanalysis/** -text\n*.csv -text\n", encoding="utf-8"
    )
    files = {
        f.relative_to(target).as_posix(): sha256(f)
        for f in sorted(target.rglob("*"))
        if f.is_file() and not f.name.startswith(".")
    }
    save_json(target / "sha256.json", files)
    print(f"Exported {len(paths)} ensembles and {len(files)} study files to {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="A new, empty snapshot path")
    export(parser.parse_args().destination.resolve())
