"""Verify portable records using only the snapshot and the study protocol."""

from math import isclose, isfinite
from statistics import fmean

import numpy as np

from .layout import (
    ABLATION,
    ARCHIVE,
    BACKBONES,
    DATASETS,
    EPSILONS,
    MAIN,
    MODELS,
    SAM,
    SHARPNESS,
    TIMINGS,
    main_runs,
    read_json,
)
from .records import sha256, table


def require(condition, location):
    if not condition:
        raise ValueError(f"Inconsistent study record: {location}")


def check_manifest(root):
    manifest = read_json(root / "sha256.json")
    actual = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file()
        and p.name not in {".gitignore", ".gitattributes", "README.md", "sha256.json"}
    }
    require(actual == set(manifest), actual.symmetric_difference(manifest))
    for name, expected in manifest.items():
        require(sha256(root / name) == expected, name)
    return len(manifest)


def index(root, name, keys, expected):
    rows = table(root / name)
    lookup = {tuple(r[k] for k in keys): r for r in rows}
    require(set(lookup) == expected and len(rows) == len(expected), name)
    return lookup


def ensemble(root, source, dataset, epsilon, sam=False):
    folder = root / source
    cfg = read_json(folder / "config.json")
    metric = read_json(folder / "metrics.json")
    for record in (cfg, metric):
        require(
            record["dataset"] == dataset
            and record["seed"] == 0
            and record["ensemble_size"] == 5
            and record["checkpoint_metric"] == "final_epoch"
            and record["fic_epsilon"] == epsilon
            and record.get("sam_rho") == (0.05 if sam else None),
            folder,
        )
    require(
        cfg["epochs"] == 1500 and metric["n_val"] == 0 and metric["n_train"] == metric["n_fit"],
        folder,
    )
    require(
        [(m["seed"], m["final_epoch"]) for m in metric["training"]]
        == [(i, 1500) for i in range(5)],
        folder,
    )
    predictions = table(folder / "test_predictions.csv")
    probs = np.load(folder / "probabilities.npy", allow_pickle=False)
    require(len(predictions) == metric["n_test"] == len(probs), folder)
    predicted = [int(r["predicted_label"]) for r in predictions]
    require(np.array_equal(predicted, probs.argmax(axis=1)), folder)
    correct = sum(int(r["true_label"]) == label for r, label in zip(predictions, predicted))
    require(isclose(correct / len(predictions), metric["accuracy"]), folder)
    return correct, len(predictions)


def verify(root=ARCHIVE):
    files = check_manifest(root)
    datasets = set(DATASETS.values())
    main = index(root, MAIN, ["dataset"], {(d,) for d in main_runs()})
    sweep = index(
        root,
        ABLATION,
        ["dataset", "epsilon"],
        {(d, e) for d in datasets for e in ("", *map(str, EPSILONS))},
    )
    for (dataset,), row in main.items():
        require(row["output_dir"] == f"main/runs/{dataset}", dataset)
    for (dataset, epsilon), row in sweep.items():
        label = f"eps{epsilon}" if epsilon else "baseline"
        require(row["source"] == f"ablation/runs/{dataset}/{label}", dataset)
    for rows, key in ((main, "output_dir"), (sweep, "source")):
        for row in rows.values():
            n, total = ensemble(
                root, row[key], row["dataset"], int(row.get("epsilon", "2") or 0) or None
            )
            require(
                int(row["correct"]) == n
                and int(row.get("n", row.get("n_test"))) == total
                and isclose(n / total, float(row["accuracy"])),
                row[key],
            )
            if key == "source":
                base = float(sweep[row["dataset"], ""]["accuracy"])
                require(
                    isclose(100 * (n / total - base), float(row["gain_pp"]), abs_tol=1e-10),
                    row[key],
                )

    pairs = index(root, BACKBONES, ["model", "dataset"], {(m, d) for m in MODELS for d in datasets})
    for (model, d), row in pairs.items():
        require(row["source"] == f"backbones/runs/{model}/{d}", d)
        path = root / row["source"]
        cfg = read_json(path / "protocol.json")
        require(
            (cfg["dataset"], cfg["model"], cfg["model_selection"], cfg["fic_epsilon"], cfg["seed"])
            == (d, model, "final-epoch", 2, 0),
            path,
        )
        truth = None
        for group in ("baseline", "fic"):
            with np.load(path / group / "test_predictions.npz", allow_pickle=False) as scores:
                actual, predicted = scores["actual"], scores["predicted"]
            require(len(actual) == cfg["test_samples"] and actual.shape == predicted.shape, path)
            require(truth is None or np.array_equal(truth, actual), path)
            require(isclose(float(row[group]), np.mean(actual == predicted)), path)
            truth = actual
        require(
            isclose(
                float(row["gain_pp"]),
                100 * (float(row["fic"]) - float(row["baseline"])),
                abs_tol=1e-10,
            ),
            path,
        )

    times = index(
        root, TIMINGS, ["dataset", "method"], {(d, m) for d in datasets for m in ("fic", "sam")}
    )
    for (d, m), row in times.items():
        require(row["output_dir"] == f"sam/runs/{d}/{m}", d)
        require(row["timing_record"] == f"sam/runs/{d}/{m}/timing.json", d)
        v = read_json(root / row["timing_record"])
        correct, total = ensemble(root, row["output_dir"], d, 2 if m == "fic" else None, m == "sam")
        require(
            v["validated"]
            and v["comparison_epsilon"] == 2
            and float(row["comparison_epsilon"]) == 2
            and v["fic_epsilon"] == (2 if m == "fic" else None)
            and v["sam_rho"] == (0.05 if m == "sam" else None)
            and row["fic_epsilon"] == ("2" if m == "fic" else "")
            and row["sam_rho"] == ("0.05" if m == "sam" else "")
            and v["dataset"] == d
            and v["method"] == m
            and v["output_dir"] == row["output_dir"]
            and v["member_seeds"] == list(range(5)),
            row,
        )
        require(
            len(v["members"]) == 5
            and all(
                member["warmup"] == 20
                and member["final_epoch"] == 1500
                and len(member["measured_seconds"]) == 100
                for member in v["members"]
            ),
            row,
        )
        samples = [x for member in v["members"] for x in member["measured_seconds"]]
        require(
            all(x > 0 and isfinite(x) for x in samples)
            and isclose(fmean(samples), v["mean_iteration_seconds"])
            and isclose(fmean(samples), float(row["mean_iteration_seconds"]))
            and isclose(correct / total, float(row["accuracy"]))
            and isclose(correct / total, v["accuracy"]),
            row,
        )
    for dataset in datasets:
        sources = [sweep[dataset, "2"]["source"], times[dataset, "fic"]["output_dir"]]
        if (dataset,) in main:
            sources.append(main[dataset,]["output_dir"])
        for filename in ("test_predictions.csv", "probabilities.npy"):
            require(len({sha256(root / path / filename) for path in sources}) == 1, dataset)
    summary = index(root, SAM, ["dataset"], {(d,) for d in datasets | {"Mean"}})
    for (d,), row in summary.items():
        require(float(row["fic_epsilon"]) == 2 and float(row["sam_rho"]) == 0.05, d)
        group = sorted(datasets) if d == "Mean" else [d]
        for method in ("fic", "sam"):
            for field, out, scale in (
                ("accuracy", "accuracy_pct", 100),
                ("mean_iteration_seconds", "ms_per_iteration", 1000),
            ):
                value = fmean(float(times[name, method][field]) for name in group)
                require(isclose(scale * value, float(row[method + "_" + out])), d)
        require(
            isclose(
                float(row["fic_accuracy_pct"]) - float(row["sam_accuracy_pct"]),
                float(row["difference_pp"]),
            ),
            d,
        )

    sharp = read_json(root / "sharpness/sharpness.json")
    landscape = read_json(root / "landscape/landscape.json")
    estimates = index(root, SHARPNESS, ["dataset"], {(d,) for d in datasets})
    require(landscape["fic_epsilon"] == sharp["evaluation"]["fic_epsilon"] == 2, "FIC threshold")
    require(landscape["dataset"] == "Handwriting" and landscape["member"] == 0, "Loss grid")
    for code, d in DATASETS.items():
        pair = sharp["datasets"][code]
        require(isclose(float(estimates[d,]["relative_reduction"]), pair["reduction"]), d)
        for name in ("baseline", "fic"):
            require(isclose(float(estimates[d,][name]), pair[name]["mean_sharpness_proxy"]), d)
            members = pair[name]["members"]
            require(
                len(members) == 5
                and all(
                    m["checkpoint_epoch"] == 1500 and (root / m["checkpoint"]).is_file()
                    for m in members
                ),
                d,
            )
            require(
                isclose(
                    fmean(m["sharpness_proxy"] for m in members), pair[name]["mean_sharpness_proxy"]
                ),
                d,
            )
        require(
            isclose(
                1 - pair["fic"]["mean_sharpness_proxy"] / pair["baseline"]["mean_sharpness_proxy"],
                pair["reduction"],
                abs_tol=1e-10,
            ),
            d,
        )
    for name in ("baseline", "fic"):
        v = landscape[name]
        grid = np.asarray(v["mean_cross_entropy"])
        require(
            sha256(root / v["checkpoint"]) == v["checkpoint_sha256"]
            and grid.shape == (21, 21)
            and isclose(grid[10, 10], v["center_loss"]),
            name,
        )
    print(
        f"Verified {files} files, {len(main)} main runs, {len(sweep)} ablation conditions, "
        f"{len(pairs)} pairs, 4,000 timed updates and both TRAIN diagnostics."
    )
    return 0
