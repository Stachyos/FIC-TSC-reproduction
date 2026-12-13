"""Export a portable snapshot of the completed study without retraining."""

import csv
import hashlib
import json
from shutil import copyfile

from . import reports
from .layout import (
    ABLATION,
    BACKBONES,
    DATASETS,
    MAIN,
    PLOTS,
    REPO,
    RESULTS,
    SAM,
    SHARPNESS,
    TIMINGS,
    condition_root,
    read_json,
)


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
    path.write_text(
        json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )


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
            "\n".join(line.rstrip() for line in log.splitlines()) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        command = read_json(src / group / "command.json")
        command[0] = "python"
        command = [arg.replace(str(REPO), ".").replace("\\", "/") for arg in command]
        save_json(folder / "command.json", command)
    save_table(dest / "comparison.csv", comparison)


def copy_diagnostics(target):
    for plot in PLOTS:
        for ext in ("png", "svg"):
            name = f"{plot}.{ext}"
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            copyfile(RESULTS / name, target / name)
    sharp = read_json(RESULTS / "sharpness/sharpness.json")
    landscape = read_json(RESULTS / "landscape/landscape.json")
    for code, dataset in DATASETS.items():
        for method, label in (("baseline", "baseline"), ("fic", "eps2")):
            for member in sharp["datasets"][code][method]["members"]:
                src = REPO / member["checkpoint"]
                source = condition_root(dataset, None if method == "baseline" else 2)
                if src != source / f"member_{member['member']}" / "best.pt":
                    raise ValueError(f"Unexpected diagnostic checkpoint {src}")
                path = target / "ablation/runs" / dataset / label / src.parent.name / "final.pt"
                member["checkpoint"] = path.relative_to(target).as_posix()
                if dataset == "Handwriting" and member["member"] == 0:
                    original = landscape[method]
                    if original["checkpoint_sha256"] != sha256(src):
                        raise ValueError("Handwriting landscape and source weights disagree")
                    original.update(checkpoint=member["checkpoint"], checkpoint_sha256=sha256(path))
    save_table(target / SHARPNESS, list(reports.sharpness_rows(sharp)))
    save_json(target / "sharpness/sharpness.json", sharp)
    save_json(target / "landscape/landscape.json", landscape)


def export(target):
    """Export each comparison with its own evidence, using shared training sources."""
    if target.exists():
        raise FileExistsError(f"Choose a new export directory: {target}")
    reports.build()
    target.mkdir(parents=True)
    for filename in (MAIN, ABLATION, BACKBONES, TIMINGS):
        rows = table(RESULTS / filename)
        for row in rows:
            dataset = row["dataset"]
            if filename == BACKBONES:
                copy_pair(RESULTS / row["source"], target / row["source"])
                continue
            key = "source" if filename == ABLATION else "output_dir"
            dest = target / row[key]
            sam = row.get("method") == "sam"
            epsilon = None if sam else int(row.get("epsilon", "2") or 0) or None
            src = condition_root(dataset, epsilon, sam=sam)
            diagnostic = filename == ABLATION and epsilon in (None, 2)
            row[key] = copy_ensemble(src, dest, target, diagnostic)
            if filename == TIMINGS:
                timing = read_json(RESULTS / row["timing_record"])
                timing["output_dir"] = row[key]
                file = dest / "timing.json"
                save_json(file, timing)
                row["timing_record"] = file.relative_to(target).as_posix()
        save_table(target / filename, rows)
    copyfile(RESULTS / SAM, target / SAM)
    copy_diagnostics(target)
    (target / ".gitignore").write_text("!**/*.pt\n!**/*.npz\n!**/*.npy\n", encoding="utf-8")
    (target / ".gitattributes").write_text("**/* -text\n*.md text eol=lf\n", encoding="utf-8")
    files = {
        f.relative_to(target).as_posix(): sha256(f)
        for f in sorted(target.rglob("*"))
        if f.is_file() and not f.name.startswith(".")
    }
    save_json(target / "sha256.json", files)
    print(f"Exported {len(files)} study files to {target}")
