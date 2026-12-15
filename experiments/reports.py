"""Summarize stored metrics without opening model files."""

import csv
from statistics import fmean

from .layout import (
    ABLATION,
    BACKBONES,
    DATASETS,
    EPSILONS,
    FLATNESS,
    FLATNESS_RUN,
    FLATNESS_UW,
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
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)
    print(f"{len(rows):3} rows  {path.relative_to(RESULTS)}")


def score(root, dataset, epsilon, *, sam=False, include_training=False):
    metrics = read_json(root / "metrics.json")
    if (
        metrics["dataset"] != dataset
        or metrics["fic_epsilon"] != epsilon
        or metrics.get("sam_rho") != (0.05 if sam else None)
    ):
        raise ValueError(f"Metrics belong to a different experiment: {root}")
    n = metrics["n_test"]
    correct = round(n * metrics["accuracy"])
    row = dict(
        dataset=dataset,
        archive=metrics["archive"],
        correct=correct,
        n_test=n,
        accuracy=correct / n,
        f1_macro=metrics["f1_macro"],
    )
    if include_training:
        training = read_json(root / "training_result.json")["training"]
        row["final_epoch"] = training[0]["final_epoch"]
        row["member_seeds"] = " ".join(str(member["seed"]) for member in training)
    row["output_dir"] = root.relative_to(RESULTS).as_posix()
    return row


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
                    source=row["output_dir"],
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


def sharpness_rows(sharp):
    for code, dataset in DATASETS.items():
        pair = sharp["datasets"][code]
        yield dict(
            dataset=dataset,
            baseline=pair["baseline"]["mean_sharpness_proxy"],
            fic=pair["fic"]["mean_sharpness_proxy"],
            relative_reduction=pair["reduction"],
        )


def flatness_pairs(members, proxies):
    """The study uses member indices 0–4 as seeds in both conditions."""
    paired = {}
    for member in members:
        pair = paired.setdefault(member["seed"], {})
        pair[member["condition"]] = member["search"]
    for condition in ("baseline", "fic"):
        for member in proxies[condition]["members"]:
            paired[member["member"]][condition + "_q"] = member["sharpness_proxy"]
    for pair in paired.values():
        yield pair["baseline"], pair["fic"], pair["fic_q"] - pair["baseline_q"]


def flatness_rows(report, proxies):
    """Compare strict within-seed orderings before averaging or rounding."""
    steps = report["evaluation"]["steps"]
    budgets = [(steps // 2, "halfway_increase"), (steps, "relative_increase")]
    for code, data in report["datasets"].items():
        pairs = list(flatness_pairs(data["members"], proxies[code]))
        proxy_lower = sum(delta_q < 0 for _, _, delta_q in pairs)
        for index, radius in enumerate(report["evaluation"]["radii"]):
            for budget, field in budgets:
                baseline, fic = [], []
                lower = agreement = 0
                for base, clipped, delta_q in pairs:
                    baseline.append(base[index][field])
                    fic.append(clipped[index][field])
                    delta = clipped[index][field] - base[index][field]
                    if delta < 0:
                        lower += 1
                    if delta_q * delta > 0:
                        agreement += 1
                yield dict(
                    dataset=DATASETS[code],
                    radius=radius,
                    steps=budget,
                    baseline_mean=fmean(baseline),
                    fic_mean=fmean(fic),
                    fic_lower=lower,
                    proxy_lower=proxy_lower,
                    agreement=agreement,
                    pairs=len(pairs),
                )


def write_flatness_summary(report, extended, proxies):
    rows = list(flatness_rows(report, proxies))
    rows.extend(flatness_rows(extended, proxies))
    write_csv(FLATNESS, rows)
    return rows


def build():
    main = [score(condition_root(d, 2), d, 2, include_training=True) for d in main_runs()]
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
    write_csv(MAIN, sorted(main, key=lambda r: r["dataset"]))
    write_csv(ABLATION, ablation)
    write_csv(BACKBONES, models)
    write_csv(TIMINGS, times)
    write_csv(SAM, paired)
    sharp = RESULTS / "sharpness/sharpness.json"
    if sharp.exists():
        proxy = read_json(sharp)
        write_csv(SHARPNESS, list(sharpness_rows(proxy)))
        flatness = RESULTS / FLATNESS_RUN
        extended = RESULTS / FLATNESS_UW
        if flatness.exists() and extended.exists():
            write_flatness_summary(read_json(flatness), read_json(extended), proxy["datasets"])
