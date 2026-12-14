"""FIC-TSC Uni. dataset preparation, training and saved-model evaluation."""

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

from .catalog import SUITES, get_datasets, resolve_dataset

DEFAULT_OUTPUT = "results/custom"


def parser():
    p = argparse.ArgumentParser(description="Train and evaluate FIC-TSC Uni. on UCR/UEA datasets")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    doctor = sub.add_parser("doctor")
    doctor.add_argument("--locked", action="store_true", help="Check the full Windows CUDA lock")
    study = sub.add_parser("study", help="Plan, run or report the complete 24-dataset study")
    study.add_argument(
        "action", choices=["plan", "status", "run", "report", "figures", "verify", "export"]
    )
    study.add_argument(
        "--fresh", action="store_true", help="Plan or start a new study without reusing results"
    )
    study.add_argument(
        "--results-dir",
        type=Path,
        help="Study directory to create with --fresh, or resume and inspect",
    )
    study.add_argument("--destination", type=Path, help="New directory for study export")
    study.add_argument(
        "--tslib-python", help="Python executable for the optional backbone environment"
    )
    d = sub.add_parser("download")
    d.add_argument("--datasets", nargs="+")
    d.add_argument("--suite", choices=list(SUITES))
    d.add_argument("--data-dir", default="data")
    for command in ["run", "train", "smoke"]:
        r = sub.add_parser(command)
        r.add_argument(
            "--config", help="JSON file of command options; explicit command options override it"
        )
        r.add_argument(
            "--models",
            "--model",
            nargs="+",
            default=["fic_tsc"],
            help="fic_tsc (default, paper MLP head + FIC) or itime (original baseline)",
        )
        r.add_argument("--datasets", nargs="+")
        r.add_argument("--suite", choices=list(SUITES))
        r.add_argument("--seeds", nargs="+", type=int, default=[0], help="Fixed experiment seed 0")
        r.add_argument("--epochs", type=int, default=2 if command == "smoke" else 1500)
        r.add_argument("--batch-size", type=int, help="Default Uni. batches: UEA=64, UCR=16")
        r.add_argument("--optimizer", choices=["adamw", "adam"])
        r.add_argument("--lr", type=float)
        r.add_argument("--weight-decay", type=float)
        r.add_argument("--scheduler", choices=["none", "plateau"])
        r.add_argument(
            "--fic",
            "--fic-enabled",
            dest="fic_enabled",
            action=argparse.BooleanOptionalAction,
            default=None,
        )
        r.add_argument(
            "--fic-epsilon", type=float, help="Fisher squared-gradient bound; Uni. default 2"
        )
        r.add_argument("--sam-rho", type=float, help="Standard L2 SAM radius; requires --no-fic")
        r.add_argument("--patience", type=int, default=0, help="Must be 0 for final-epoch training")
        r.add_argument(
            "--val-fraction",
            type=float,
            help="0 uses all official TRAIN samples; positive values hold out validation data",
        )
        r.add_argument("--normalization", choices=["train", "none"], default="train")
        r.add_argument("--device", default="auto")
        r.add_argument("--threads", type=int, default=4)
        r.add_argument("--data-dir", default="data")
        r.add_argument("--output-dir", default="results/smoke" if command == "smoke" else None)
        r.add_argument(
            "--single-run",
            action="store_true",
            help="Store a single dataset directly in its own output directory",
        )
        r.add_argument("--ensemble-size", type=int, default=5, help="Fixed member seeds 0 to 4")
        r.add_argument("--max-train", type=int, default=24 if command == "smoke" else None)
        r.add_argument("--max-test", type=int, default=16 if command == "smoke" else None)
        r.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
        r.add_argument("--checkpoint-every", type=int, default=1 if command == "smoke" else 50)
        r.add_argument("--log-every", type=int, default=1 if command == "smoke" else 50)
        r.add_argument(
            "--auto-batch",
            action=argparse.BooleanOptionalAction,
            default=False,
            help="Optionally probe CUDA memory and record a smaller physical batch if needed",
        )
        r.add_argument("--overwrite", action="store_true")
        r.add_argument("--fail-fast", action="store_true")
    t = sub.add_parser("test", help="Evaluate saved ensemble members without training")
    t.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    t.add_argument("--datasets", nargs="+")
    t.add_argument("--suite", choices=list(SUITES))
    t.add_argument("--seeds", nargs="+", type=int)
    t.add_argument("--data-dir", help="Override saved dataset cache directory")
    t.add_argument("--device", default="auto")
    t.add_argument(
        "--batch-size",
        type=int,
        help="Inference batch size; saved training batch is used by default",
    )
    t.add_argument("--threads", type=int, default=4)
    t.add_argument("--fail-fast", action="store_true")
    r = sub.add_parser("report")
    r.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    r.add_argument("--profile", choices=["benchmark", "smoke", "all"], default="benchmark")
    s = sub.add_parser("status")
    s.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    return p


def parse_args(argv=None):
    tokens = list(sys.argv[1:] if argv is None else argv)
    p = parser()
    initial = p.parse_args(tokens)
    config_path = getattr(initial, "config", None)
    if not config_path:
        return _resolve_args(initial)
    payload = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        p.error("Configuration must be a JSON object")
    allowed = set(vars(initial)) - {"command", "config"}
    extra = set(payload) - allowed
    if extra:
        p.error(f"Unknown configuration keys: {sorted(extra)}")
    explicit = {token.split("=", 1)[0] for token in tokens[1:] if token.startswith("--")}
    if "--suite" in explicit:
        payload.pop("datasets", None)
    if "--datasets" in explicit:
        payload.pop("suite", None)
    flags = []
    for key, value in payload.items():
        if value is None:
            continue
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if key in {"resume", "auto_batch", "fic_enabled"}:
                flags.append(flag if value else "--no-" + key.replace("_", "-"))
            elif value:
                flags.append(flag)
        elif isinstance(value, list):
            flags.extend([flag, *[str(item) for item in value]])
        else:
            flags.extend([flag, str(value)])
    return _resolve_args(p.parse_args([tokens[0], *flags, *tokens[1:]]))


def _resolve_args(args):
    if args.command not in {"run", "train", "smoke"}:
        return args
    from .models import canonical_model
    from .protocols import resolve_training_options

    models = list(dict.fromkeys(canonical_model(name) for name in args.models))
    if len(models) != 1:
        raise ValueError("Select exactly one model per experiment plan: fic_tsc or itime")
    args.models = models
    options = resolve_training_options(models[0], None, vars(args))
    for key, value in options.items():
        setattr(args, key, value)
    if args.output_dir is None:
        args.output_dir = DEFAULT_OUTPUT if args.model == "fic_tsc" else "results/itime"
    return args


def _test_saved_plan(args):
    """Read recorded checkpoints; never create a plan or invoke a trainer."""
    if args.datasets and args.suite:
        raise ValueError("Use --datasets or --suite, not both")
    if args.threads < 1 or (args.batch_size is not None and args.batch_size < 1):
        raise ValueError("threads and inference batch-size must be positive")
    root = Path(args.output_dir).resolve()
    plan_path = root / "run_plan.json"
    if not plan_path.is_file():
        raise ValueError(f"No saved experiment plan in {root}; run train first")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    from .models import canonical_model

    model = canonical_model(plan.get("training", {}).get("model", "itime"))
    label = "FIC-TSC" if model == "fic_tsc" else "InceptionTime"
    names = (
        get_datasets(args.datasets or args.suite)
        if args.datasets or args.suite
        else list(plan["datasets"])
    )
    seeds = list(plan["seeds"]) if args.seeds is None else args.seeds
    if seeds != [0] or plan.get("seeds") != [0]:
        raise ValueError("Evaluation requires a single experiment with seed 0")
    if plan.get("training", {}).get("checkpoint_metric") != "final_epoch":
        raise ValueError("Evaluation requires a final-epoch plan")
    if set(names) - set(plan["datasets"]) or set(seeds) - set(plan["seeds"]):
        raise ValueError("Test datasets/seeds must be part of the saved experiment plan")
    import torch

    torch.set_num_threads(args.threads)
    from .progress import planned_folder, update_plan
    from .runner import save_json, test_experiment

    failures = []
    complete = 0
    try:
        for name in names:
            for seed in seeds:
                previous = plan["runs"][f"{name}/seed_{seed}"]
                # Re-evaluation must not invalidate a previously committed result.
                reevaluating = previous.get("state") == "complete"
                details = (
                    {"output_dir": previous["output_dir"]} if previous.get("output_dir") else {}
                )
                try:
                    if not details:
                        raise ValueError(
                            f"No recorded trained ensemble for {name} seed={seed}; run train first"
                        )
                    folder = planned_folder(root, details["output_dir"], model, name, seed, plan)
                    if folder is None:
                        raise ValueError(
                            "Saved run directory does not match this dataset/seed in the experiment plan"
                        )
                    if not reevaluating:
                        update_plan(root, plan, name, seed, "testing", **details)
                    print(f"TEST {label} / {name} seed={seed}", flush=True)
                    result = test_experiment(
                        folder,
                        data_dir=args.data_dir,
                        device=args.device,
                        batch_size=args.batch_size,
                    )
                    if result.get("dataset") != name or result.get("seed") != seed:
                        raise ValueError(
                            "Saved model result does not match the planned dataset/seed"
                        )
                    if result.get("model", model) != model:
                        raise ValueError(
                            "Saved model result does not match the model in the experiment plan"
                        )
                    if Path(result["output_dir"]).resolve() != folder:
                        raise ValueError("Test results must remain in the saved ensemble directory")
                    if not reevaluating:
                        update_plan(root, plan, name, seed, "complete", **details)
                    complete += 1
                except KeyboardInterrupt:
                    if not reevaluating:
                        update_plan(root, plan, name, seed, "interrupted", stage="test", **details)
                    raise
                except Exception as exc:
                    traceback.print_exc()
                    failures.append(
                        dict(
                            dataset=name,
                            seed=seed,
                            error=str(exc),
                            traceback=traceback.format_exc(),
                        )
                    )
                    if not reevaluating:
                        update_plan(
                            root,
                            plan,
                            name,
                            seed,
                            "failed",
                            stage="test",
                            error=str(exc),
                            **details,
                        )
                    save_json(root / "test_failures.json", failures)
                    if args.fail_fast:
                        raise
    except KeyboardInterrupt:
        print(
            "Testing interrupted. Re-run test to evaluate saved checkpoints again; no training is needed.",
            flush=True,
        )
        return 130
    save_json(root / "test_failures.json", failures)
    from .report import make_report

    if not plan.get("single_run"):
        make_report(args.output_dir, plan.get("training", {}).get("profile", "benchmark"))
    print(
        f"Tested {complete}/{len(names) * len(seeds)} experiments; failures: {len(failures)}",
        flush=True,
    )
    return 1 if failures else 0


def main(argv=None):
    args = parse_args(argv)
    if args.command == "study":
        from experiments.study import execute

        return execute(
            args.action,
            args.tslib_python,
            args.destination,
            fresh=args.fresh,
            results_dir=args.results_dir,
        )
    if args.command == "list":
        for name, datasets in SUITES.items():
            print(f"{name}: {len(datasets)} datasets")
        for name in get_datasets("fic_uni8"):
            print(f"  {resolve_dataset(name)[1]}  {name}")
        return 0
    if args.command == "doctor":
        if args.locked:
            from .environment import check_lock

            return check_lock()
        from .runner import environment

        print(json.dumps(environment(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "status":
        from .progress import show_status

        show_status(args.output_dir)
        return 0
    if args.command == "report":
        from .report import make_report

        make_report(args.output_dir, args.profile)
        return 0
    if args.command == "test":
        return _test_saved_plan(args)
    if args.datasets and args.suite:
        raise ValueError("Use --datasets or --suite, not both")
    default_suite = (
        "smoke"
        if args.command == "smoke"
        else "selected40"
        if getattr(args, "model", None) == "itime"
        else "fic_uni8"
    )
    names = get_datasets(args.datasets or args.suite or default_suite)
    from .data import load_dataset

    if args.command == "download":
        for name in names:
            ds = load_dataset(name, data_dir=args.data_dir, normalization="none")
            print(
                f"{ds.name}: train={ds.X_train.shape}, test={ds.X_test.shape}, classes={ds.n_classes}",
                flush=True,
            )
        return 0
    if (
        args.epochs < 1
        or args.ensemble_size < 1
        or args.threads < 1
        or (args.batch_size is not None and args.batch_size < 2)
    ):
        raise ValueError("epochs, ensemble-size and threads must be positive; batch-size >= 2")
    if (
        not math.isfinite(args.lr)
        or args.lr <= 0
        or not math.isfinite(args.weight_decay)
        or args.weight_decay < 0
        or args.patience < 0
    ):
        raise ValueError("Invalid training parameters")
    if not 0 <= args.val_fraction < 1 or min(args.checkpoint_every, args.log_every) < 1:
        raise ValueError(
            "val-fraction must be in [0, 1); checkpoint/log intervals must be positive"
        )
    if args.fic_epsilon is not None and (
        not math.isfinite(args.fic_epsilon) or args.fic_epsilon <= 0
    ):
        raise ValueError("fic-epsilon must be finite and positive")
    if args.sam_rho is not None and (
        not math.isfinite(args.sam_rho) or args.sam_rho < 0 or args.fic_enabled
    ):
        raise ValueError("sam-rho must be nonnegative and finite, with --no-fic")
    if args.model == "fic_tsc" and args.auto_batch:
        raise ValueError(
            "FIC-TSC uses its configured physical batches; --auto-batch is supported only for the itime baseline"
        )
    if any(value is not None and value < 1 for value in (args.max_train, args.max_test)):
        raise ValueError("Subset limits must be positive")
    import torch

    torch.set_num_threads(args.threads)
    from .progress import prepare_plan, update_plan
    from .runner import run_experiment, save_json

    cfg = vars(args).copy()
    for key in [
        "command",
        "config",
        "models",
        "datasets",
        "suite",
        "seeds",
        "fail_fast",
        "threads",
    ]:
        cfg.pop(key, None)
    if not cfg["single_run"]:
        cfg.pop("single_run")
    cfg["profile"] = (
        "smoke" if args.command == "smoke" or args.max_train or args.max_test else "benchmark"
    )
    cfg["model_config"] = {}
    plan = prepare_plan(args.output_dir, names, args.seeds, cfg)
    print(
        f"Plan: {len(names)} datasets x {len(args.seeds)} experiment(s) x "
        f"{args.ensemble_size} members x {args.epochs} epochs; output={args.output_dir}",
        flush=True,
    )
    failures = []
    complete = 0
    try:
        for name in names:
            try:
                ds = load_dataset(name, data_dir=args.data_dir, normalization="none")
            except Exception as exc:
                failures.append(
                    dict(dataset=name, error=str(exc), traceback=traceback.format_exc())
                )
                for seed in args.seeds:
                    previous = plan["runs"][f"{name}/seed_{seed}"]
                    details = (
                        {"output_dir": previous["output_dir"]} if previous.get("output_dir") else {}
                    )
                    update_plan(
                        args.output_dir, plan, name, seed, "failed", error=str(exc), **details
                    )
                save_json(Path(args.output_dir) / "failures.json", failures)
                if args.fail_fast:
                    raise
                traceback.print_exc()
                continue
            for seed in args.seeds:
                previous = plan["runs"][f"{name}/seed_{seed}"]
                details = (
                    {"output_dir": previous["output_dir"]} if previous.get("output_dir") else {}
                )
                update_plan(args.output_dir, plan, name, seed, "running", **details)
                label = "FIC-TSC" if args.model == "fic_tsc" else "InceptionTime"
                print(f"START {label} / {name} seed={seed}", flush=True)
                try:

                    def on_start(out):
                        update_plan(
                            args.output_dir, plan, name, seed, "running", output_dir=str(out)
                        )

                    if args.command == "train":
                        result = run_experiment(
                            ds, args.model, seed, cfg, on_start=on_start, stage="train"
                        )
                    else:
                        result = run_experiment(ds, args.model, seed, cfg, on_start=on_start)
                    state = "trained" if result.get("training_only") else "complete"
                    update_plan(
                        args.output_dir, plan, name, seed, state, output_dir=result["output_dir"]
                    )
                    complete += 1
                except KeyboardInterrupt:
                    previous = plan["runs"][f"{name}/seed_{seed}"]
                    details = (
                        {"output_dir": previous["output_dir"]} if "output_dir" in previous else {}
                    )
                    update_plan(args.output_dir, plan, name, seed, "interrupted", **details)
                    raise
                except Exception as exc:
                    traceback.print_exc()
                    failures.append(
                        dict(
                            dataset=name,
                            seed=seed,
                            error=str(exc),
                            traceback=traceback.format_exc(),
                        )
                    )
                    previous = plan["runs"][f"{name}/seed_{seed}"]
                    details = (
                        {"output_dir": previous["output_dir"]} if "output_dir" in previous else {}
                    )
                    update_plan(
                        args.output_dir, plan, name, seed, "failed", error=str(exc), **details
                    )
                    save_json(Path(args.output_dir) / "failures.json", failures)
                    if args.fail_fast:
                        raise
            del ds
    except KeyboardInterrupt:
        print("Interrupted. Re-run the same command to resume from saved checkpoints.", flush=True)
        return 130
    if failures or not args.single_run or (Path(args.output_dir) / "failures.json").exists():
        save_json(Path(args.output_dir) / "failures.json", failures)
    if args.command == "train":
        from .progress import show_status

        show_status(args.output_dir)
    elif not args.single_run:
        from .report import make_report

        make_report(args.output_dir, cfg["profile"])
    print(
        f"Completed {complete}/{len(names) * len(args.seeds)} experiments; failures: {len(failures)}",
        flush=True,
    )
    return 1 if failures else 0
