"""Summarize stored metrics without opening model files."""

import csv
from shutil import copyfile
from statistics import fmean

from .layout import (
    ABLATION,
    BACKBONES,
    DATASETS,
    EPSILONS,
    MAIN,
    MODELS,
    RESULTS,
    SAM,
    SHARPNESS,
    TIMINGS,
    cached_timing,
    condition_root,
    main_runs,
    pair_root,
    read_json,
    timing_root,
)


def write_csv(name, rows):
    path = RESULTS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)
    print(f"{len(rows):3} rows  {path.relative_to(RESULTS)}")


def score(root, dataset, epsilon, *, sam=False):
    metrics = read_json(root / "metrics.json")
    if (
        metrics["dataset"] != dataset
        or metrics["fic_epsilon"] != epsilon
        or metrics.get("sam_rho") != (0.05 if sam else None)
    ):
        raise ValueError(f"Metrics belong to a different experiment: {root}")
    n = metrics["n_test"]
    correct = round(n * metrics["accuracy"])
    return dict(
        dataset=dataset,
        archive=metrics["archive"],
        correct=correct,
        n_test=n,
        accuracy=correct / n,
        f1_macro=metrics["f1_macro"],
        final_epoch=metrics["training"][0]["final_epoch"],
        member_seeds=" ".join(str(member["seed"]) for member in metrics["training"]),
        output_dir=root.relative_to(RESULTS).as_posix(),
    )


def ablation_rows():
    rows = []
    for dataset in DATASETS.values():
        for eps in (None, *EPSILONS):
            root = condition_root(dataset, eps)
            row = score(root, dataset, eps)
            if eps is None:
                base = row["accuracy"]
            rows.append(
                dict(
                    dataset=dataset,
                    epsilon=eps,
                    correct=row["correct"],
                    n=row["n_test"],
                    accuracy=row["accuracy"],
                    gain_pp=100 * (row["accuracy"] - base),
                    source=root.relative_to(RESULTS).as_posix(),
                )
            )
    return rows


def pair_row(dataset, model):
    from .backbones.run_pair import read_pair

    root = pair_root(dataset, model)
    baseline, fic = read_pair(root, model, dataset)
    return dict(
        model=model,
        dataset=dataset,
        seed=0,
        epoch=baseline["epochs_trained"],
        baseline=baseline["accuracy"],
        fic=fic["accuracy"],
        gain_pp=100 * (fic["correct"] - baseline["correct"]) / baseline["test_samples"],
        source=root.relative_to(RESULTS).as_posix(),
    )


def timing_row(dataset, method):
    path = timing_root(dataset, method)
    sam = method == "sam"
    eps = None if sam else 2
    training = condition_root(dataset, eps, sam=sam)
    record = cached_timing(path, 2)
    if record is None:
        raise ValueError(f"Missing timing for epsilon 2 in {path}")
    metric = score(training, dataset, eps, sam=sam)
    return dict(
        dataset=dataset,
        method=method,
        comparison_epsilon=2,
        fic_epsilon=eps,
        sam_rho=record["sam_rho"],
        accuracy=metric["accuracy"],
        mean_iteration_seconds=fmean(x for m in record["members"] for x in m["measured_seconds"]),
        gpu=record["gpu"],
        output_dir=metric["output_dir"],
        timing_record=(path / "result.json").relative_to(RESULTS).as_posix(),
    )


def share_predictions(source, dest):
    """Keep each experiment readable on its own without cloning optimizer state."""
    if (dest / "run_plan.json").exists():
        raise ValueError(f"Refusing to overwrite an independent training run: {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("test_predictions.csv", "probabilities.npy", "metrics.json", "config.json"):
        copyfile(source / name, dest / name)
    return dest.relative_to(RESULTS).as_posix()


def sharpness_rows(sharp):
    for code, dataset in DATASETS.items():
        pair = sharp["datasets"][code]
        yield dict(
            dataset=dataset,
            baseline=pair["baseline"]["mean_sharpness_proxy"],
            fic=pair["fic"]["mean_sharpness_proxy"],
            relative_reduction=pair["reduction"],
        )


def build():
    main = [score(condition_root(d, 2), d, 2) for d in main_runs()]
    ablation = ablation_rows()
    models = [pair_row(d, m) for m in MODELS for d in DATASETS.values()]
    times, paired = [], []
    for d in DATASETS.values():
        fic, sam = (timing_row(d, m) for m in ("fic", "sam"))
        times.extend([fic, sam])
        fic_accuracy, sam_accuracy = fic["accuracy"], sam["accuracy"]
        paired.append(
            dict(
                dataset=d,
                fic_epsilon=2,
                sam_rho=0.05,
                fic_accuracy_pct=100 * fic_accuracy,
                sam_accuracy_pct=100 * sam_accuracy,
                difference_pp=100 * (fic_accuracy - sam_accuracy),
                fic_ms_per_iteration=1000 * fic["mean_iteration_seconds"],
                sam_ms_per_iteration=1000 * sam["mean_iteration_seconds"],
            )
        )
    paired.append(
        dict(
            dataset="Mean", **{k: fmean(r[k] for r in paired) for k in paired[0] if k != "dataset"}
        )
    )
    for row in ablation:
        if row["epsilon"] == 2 and row["dataset"] in main_runs():
            dest = RESULTS / "ablation/runs" / row["dataset"] / "eps2"
            row["source"] = share_predictions(RESULTS / row["source"], dest)
    for row in times:
        if row["method"] == "fic":
            dest = RESULTS / "sam/runs" / row["dataset"] / "fic"
            row["output_dir"] = share_predictions(RESULTS / row["output_dir"], dest)
    write_csv(MAIN, sorted(main, key=lambda r: r["dataset"]))
    write_csv(ABLATION, ablation)
    write_csv(BACKBONES, models)
    write_csv(TIMINGS, times)
    write_csv(SAM, paired)
    sharp = RESULTS / "sharpness/sharpness.json"
    if sharp.exists():
        write_csv(SHARPNESS, list(sharpness_rows(read_json(sharp))))
