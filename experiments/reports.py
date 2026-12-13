"""Build tables from verified predictions and measurements, without retraining."""

import csv
from math import isclose, isfinite
import re
from statistics import fmean

from .layout import (
    DATASETS,
    EPSILONS,
    MODELS,
    REPO,
    REPORTS,
    ROOT,
    checked_run,
    condition_root,
    main_runs,
    pair_root,
    read_json,
    sam_root,
    timing_root,
)


def write_csv(name, rows):
    path = REPORTS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)
    print(f"{len(rows):3} rows  {path.relative_to(REPO)}")


def score(root, dataset, epsilon, *, sam=False):
    folder, cfg = checked_run(root, dataset, epsilon, sam=sam)
    metrics = read_json(folder / "metrics.json")
    with (folder / "test_predictions.csv").open(encoding="utf-8-sig") as stream:
        predictions = list(csv.DictReader(stream))
    n = len(predictions)
    correct = sum(r["true_label"] == r["predicted_label"] for r in predictions)
    if (
        not n
        or n != metrics["n_test"]
        or metrics["dataset"] != dataset
        or metrics["fic_epsilon"] != epsilon
        or metrics["n_val"] != 0
        or metrics["n_fit"] != metrics["n_train"]
        or metrics["checkpoint_metric"] != "final_epoch"
        or not isclose(metrics["accuracy"], correct / n)
    ):
        raise ValueError(f"Protocol or predictions do not match {folder}")
    return dict(
        dataset=dataset,
        archive=cfg["archive"],
        correct=correct,
        n_test=n,
        accuracy=correct / n,
        f1_macro=metrics["f1_macro"],
        final_epoch=1500,
        member_seeds="0 1 2 3 4",
        output_dir=folder.relative_to(REPO).as_posix(),
    )


def ablation_rows():
    rows = []
    for _, dataset, sweep in DATASETS:
        for eps in (None, *EPSILONS):
            root = condition_root(dataset, sweep, eps)
            row = score(root, dataset, eps)
            identity = read_json(REPO / row["output_dir"] / "config.json")["dataset_identity"]
            if eps is None:
                base, reference = row["accuracy"], identity
            if identity != reference:
                raise ValueError(f"Dataset changed during the {dataset} ablation")
            rows.append(
                dict(
                    dataset=dataset,
                    epsilon=eps,
                    correct=row["correct"],
                    n=row["n_test"],
                    accuracy=row["accuracy"],
                    gain_pp=100 * (row["accuracy"] - base),
                    source=root.relative_to(REPO).as_posix(),
                )
            )
    return rows


def read_predictions(root, group):
    import numpy as np

    (file,) = (root / group / "test_results").glob("*/test_predictions.npz")
    with np.load(file, allow_pickle=False) as scores:
        actual, predicted = scores["actual"], scores["predicted"]
    if actual.ndim != 1 or predicted.shape != actual.shape or not len(actual):
        raise ValueError(f"{file}: invalid prediction arrays")
    correct = int(np.count_nonzero(actual == predicted))
    log = (root / group / "run.log").read_text(encoding="utf-8", errors="replace")
    (reported,) = re.findall(r"^accuracy:([0-9.]+)$", log, flags=re.MULTILINE)
    if abs(float(reported) - correct / len(actual)) > 1e-12:
        raise ValueError(f"{file}: saved predictions disagree with score")
    return actual, correct


def pair_row(code, dataset, model):
    import numpy as np

    root = pair_root(code, model)
    if not root:
        raise FileNotFoundError(f"Missing {model} pair for {dataset}")
    cfg = read_json(root / "protocol.json")
    if (cfg["model"], cfg["dataset"], cfg["seed"], cfg["fic_epsilon"], cfg["model_selection"]) != (
        model,
        dataset,
        0,
        2,
        "final-epoch",
    ):
        raise ValueError(f"Unexpected comparison protocol in {root}")
    actual, baseline = read_predictions(root, "baseline")
    other, fic = read_predictions(root, "fic")
    n = len(actual)
    if n != cfg["test_samples"] or not np.array_equal(actual, other):
        raise ValueError(f"Mismatched labels in {root}")
    with (root / "comparison.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if [(r["group"], int(r["epochs_trained"]), int(r["correct"])) for r in rows] != [
        ("baseline", cfg["train_epochs"], baseline),
        ("fic", cfg["train_epochs"], fic),
    ]:
        raise ValueError(f"Unexpected epochs or test counts in {root}")
    return dict(
        model=model,
        dataset=dataset,
        seed=0,
        epoch=cfg["train_epochs"],
        baseline=baseline / n,
        fic=fic / n,
        gain_pp=100 * (fic - baseline) / n,
        source=root.name,
    )


def timing_row(code, dataset, sweep, method):
    path = timing_root(code, method)
    if not path:
        raise FileNotFoundError(f"Missing timing for {dataset}/{method}")
    record = read_json(path / "result.json")
    sam = method == "sam"
    eps = None if sam else 2
    training = sam_root(code) if sam else condition_root(dataset, sweep, 2)
    metric = score(training, dataset, eps, sam=sam)
    samples = [x for m in record["members"] for x in m["measured_seconds"]]
    if (
        not record["validated"]
        or record["dataset"] != dataset
        or record["method"] != method
        or record["comparison_epsilon"] != 2
        or record["fic_epsilon"] != eps
        or record["sam_rho"] != (0.05 if sam else None)
        or [m["seed"] for m in record["members"]] != list(range(5))
        or any(
            m["final_epoch"] != 1500 or len(m["measured_seconds"]) != 100 or m["warmup"] != 20
            for m in record["members"]
        )
        or not all(isfinite(x) and x > 0 for x in samples)
        or not isclose(fmean(samples), record["mean_iteration_seconds"])
        or not isclose(metric["accuracy"], record["accuracy"])
        or (REPO / record["output_dir"]).resolve() != (REPO / metric["output_dir"]).resolve()
    ):
        raise ValueError(f"Invalid benchmark in {path}")
    return dict(
        dataset=dataset,
        method=method,
        comparison_epsilon=2,
        fic_epsilon=eps,
        sam_rho=record["sam_rho"],
        accuracy=record["accuracy"],
        mean_iteration_seconds=fmean(samples),
        gpu=record["gpu"],
        output_dir=metric["output_dir"],
        timing_record=(path / "result.json").relative_to(ROOT).as_posix(),
    )


def build():
    main = [score(ROOT / group, d, 2) for group, d in main_runs()]
    if len({r["dataset"] for r in main}) != 24:
        raise ValueError("Expected 24 distinct main datasets")
    ablation = ablation_rows()
    models = [pair_row(k, d, m) for m in MODELS for k, d, _ in DATASETS]
    times, paired = [], []
    for k, d, s in DATASETS:
        fic, sam = (timing_row(k, d, s, m) for m in ("fic", "sam"))
        if fic["gpu"] != sam["gpu"]:
            raise ValueError(f"Different devices for {d}")
        times.extend([fic, sam])
        paired.append(
            dict(
                dataset=d,
                fic_epsilon=2,
                sam_rho=0.05,
                fic_accuracy_pct=100 * fic["accuracy"],
                sam_accuracy_pct=100 * sam["accuracy"],
                difference_pp=100 * (fic["accuracy"] - sam["accuracy"]),
                fic_ms_per_iteration=1000 * fic["mean_iteration_seconds"],
                sam_ms_per_iteration=1000 * sam["mean_iteration_seconds"],
            )
        )
    paired.append(
        dict(dataset="Mean", **{k: fmean(r[k] for r in paired) for k in paired[0] if k != "dataset"})
    )
    write_csv("fic_24.csv", sorted(main, key=lambda r: r["dataset"]))
    write_csv("ablation.csv", ablation)
    write_csv("model_pairs.csv", models)
    write_csv("timings.csv", times)
    write_csv("sam_fic_eps2.csv", paired)
