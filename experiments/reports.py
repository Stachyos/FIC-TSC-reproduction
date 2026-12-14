"""Build tables from verified predictions and measurements, without retraining."""

import csv
from math import isclose, isfinite
from shutil import copyfile
from statistics import fmean

from tsbench.identity import same_dataset

from .layout import (
    ABLATION,
    BACKBONES,
    DATASETS,
    EPSILONS,
    MAIN,
    MODELS,
    REPO,
    RESULTS,
    SAM,
    SHARPNESS,
    TIMINGS,
    checked_run,
    checked_training,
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
        output_dir=folder.relative_to(RESULTS).as_posix(),
    )


def ablation_rows():
    rows = []
    for dataset in DATASETS.values():
        for eps in (None, *EPSILONS):
            root = condition_root(dataset, eps)
            row = score(root, dataset, eps)
            identity = read_json(RESULTS / row["output_dir"] / "config.json")["dataset_identity"]
            if eps is None:
                base, reference = row["accuracy"], identity
            if not same_dataset(identity, reference):
                raise ValueError(f"Dataset changed during the {dataset} ablation")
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


def read_timing(path, dataset, method, folder):
    """Validate a stored measurement against its training source, independent of this GPU."""

    if not (path / "result.json").is_file():
        raise FileNotFoundError(f"Missing timing for {dataset}/{method}")
    record = read_json(path / "result.json")
    sam = method == "sam"
    eps = None if sam else 2
    cfg = checked_training(folder, dataset, eps, sam=sam)
    state = read_json(path / "state.json")
    metric = read_json(folder / "metrics.json")
    launch = read_json(path / "launch.json")
    if not launch.get("source_sha256") or launch["gpu"] != record["gpu"]:
        raise ValueError(f"Missing or inconsistent timing provenance in {path}")
    samples = [x for m in record["members"] for x in m["measured_seconds"]]
    if (
        not record["validated"]
        or state["phase"] != "complete"
        or not state["validated"]
        or cfg["archive"] != "UEA"
        or record["training_revision"] != cfg["code_revision"]
        or metric["dataset"] != dataset
        or metric["n_val"] != 0
        or metric["checkpoint_metric"] != "final_epoch"
        or record["test_samples"] <= 0
        or record["test_samples"] != metric["n_test"]
        or not isclose(record["correct"] / record["test_samples"], record["accuracy"])
        or record["dataset"] != dataset
        or record["method"] != method
        or record["comparison_epsilon"] != 2
        or record["fic_epsilon"] != eps
        or record["sam_rho"] != (0.05 if sam else None)
        or record["member_seeds"] != list(range(5))
        or [m["seed"] for m in record["members"]] != list(range(5))
        or any(
            m["final_epoch"] != 1500
            or len(m["measured_seconds"]) != 100
            or m["warmup"] != 20
            or m["iterations"] != 100
            or not isclose(fmean(m["measured_seconds"]), m["mean_iteration_seconds"])
            for m in record["members"]
        )
        or not all(isfinite(x) and x > 0 for x in samples)
        or not isclose(fmean(samples), record["mean_iteration_seconds"])
        or not isclose(metric["accuracy"], record["accuracy"])
        or (REPO / record["output_dir"]).resolve() != folder.resolve()
    ):
        raise ValueError(f"Invalid benchmark in {path}")
    return record


def check_pair(fic_path, sam_path):
    if not (fic_path / "result.json").is_file():
        raise FileNotFoundError(f"Missing matching FIC timing at {fic_path}")
    fic, sam = (read_json(p / "result.json") for p in (fic_path, sam_path))
    left, right = (read_json(REPO / r["output_dir"] / "config.json") for r in (fic, sam))
    if left["model_config"] != right["model_config"] or not same_dataset(
        left["dataset_identity"], right["dataset_identity"]
    ):
        raise ValueError("FIC and SAM used different data or model settings")
    if any(fic[k] != sam[k] for k in ("gpu", "torch_version", "dataset", "comparison_epsilon")) or (
        read_json(fic_path / "launch.json")["source_sha256"]
        != read_json(sam_path / "launch.json")["source_sha256"]
    ):
        raise ValueError("FIC and SAM were measured under different conditions")


def timing_row(dataset, method):
    path = timing_root(dataset, method)
    sam = method == "sam"
    eps = None if sam else 2
    training = condition_root(dataset, eps, sam=sam)
    metric = score(training, dataset, eps, sam=sam)
    record = read_timing(path, dataset, method, training)
    if sam:
        check_pair(timing_root(dataset, "fic"), path)
    return dict(
        dataset=dataset,
        method=method,
        comparison_epsilon=2,
        fic_epsilon=eps,
        sam_rho=record["sam_rho"],
        accuracy=record["accuracy"],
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
    if len({r["dataset"] for r in main}) != 24:
        raise ValueError("Expected 24 distinct main datasets")
    ablation = ablation_rows()
    models = [pair_row(d, m) for m in MODELS for d in DATASETS.values()]
    times, paired = [], []
    for d in DATASETS.values():
        fic, sam = (timing_row(d, m) for m in ("fic", "sam"))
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
