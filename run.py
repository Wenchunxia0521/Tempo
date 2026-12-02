"""Offline reproduction commands for the Tempo paper."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from mywf.unified_data import dataset_source, tempo_pair_source

from mywf.data import (
    PACKET_CHECKPOINTS, load_cw_data, splits_for_source, save_splits,
)
from mywf.train import train_and_calibrate, recalibrate_run
from mywf.replay import replay_on_test
from mywf.selection_comparison import run_selection_comparison
from mywf.baseline import (
    BASELINE_CONFIGS,
    CYCLIC_FIXED_CHECKPOINT_REGIME,
    train_baseline,
    eval_baseline_at_checkpoints,
)
from mywf.timing import measure_end_to_end_suite
from mywf.holmes import (
    evaluate_holmes_checkpoints,
    prepare_holmes_splits,
    save_holmes_checkpoint_results,
)
from mywf.utils import DEFAULT_SEED, atomic_file
from mywf.openworld.baseline import (
    evaluate_openworld_baselines,
    train_openworld_baselines,
)
from mywf.openworld.comparison import compare_openworld_results
from mywf.openworld.data import (
    load_ow_data,
    openworld_splits_for_source,
    verify_source_sha256,
)
from mywf.openworld.holmes import (
    evaluate_holmes_openworld_checkpoints,
    openworld_holmes_commands,
    prepare_openworld_holmes_data,
    validate_holmes_openworld_contract,
)
from mywf.openworld.kplusone import (
    KPLUSONE_DEFAULTS,
    train_and_calibrate_kplusone,
    recalibrate_kplusone_run,
    replay_kplusone_on_test,
)
from mywf.utils import sha256_file


# ---------------------------------------------------------------------------
# Shared config
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "source_path": dataset_source("CW"),
    "num_classes": 95,
    "seed": DEFAULT_SEED,
    "hidden_size": 256,
    "dropout": 0.2,
    "stop_input_mode": "hidden_uncertainty",
    "batch_size": 128,
    "num_workers": 4,
    "epochs": 15,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "grad_clip": 1.0,
    "patience": 8,
    "alpha_aux": 0.5,
    "lambda_early": 0.5,
    "expected_ce_weight": 1.0,
    "max_accuracy_drop": 0.05,
    "confidence": 0.95,
    "max_candidates": 101,
}


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    return requested


def seed_from_args(args) -> int:
    """Return the experiment seed shared by every random component."""
    return int(getattr(args, "seed", DEFAULT_SEED))


def add_seed_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)


def run_holmes_commands(commands, cwd, env, runner=None) -> None:
    """Run Holmes pipeline steps and stop immediately on the first failure."""
    if runner is None:
        import subprocess

        runner = subprocess.run
    for step_name, command in commands:
        print(f"\n{'=' * 60}")
        print(f"[Holmes] Step: {step_name}")
        print(f"[Holmes] CMD: {' '.join(command)}")
        print(f"{'=' * 60}")
        runner(command, check=True, env=env, cwd=str(cwd))


def load_our_fixed_metrics(
    csv_path: str | Path,
) -> dict[int, dict[str, float]]:
    """Load and validate MYWF's fixed-checkpoint replay table."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    required_metrics = (
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
    )
    rows: dict[int, dict[str, float]] = {}
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required_columns = {"checkpoint_packets", *required_metrics}
        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            raise ValueError("MYWF metrics CSV is missing required columns")
        for row in reader:
            checkpoint = int(row["checkpoint_packets"])
            if checkpoint in rows:
                raise ValueError(f"duplicate checkpoint {checkpoint}")
            rows[checkpoint] = {
                metric: float(row[metric]) for metric in required_metrics
            }
    if tuple(rows) != PACKET_CHECKPOINTS:
        raise ValueError("MYWF metrics CSV must contain the exact nine checkpoints")
    return rows


def combine_comparison_results(
    external: dict[str, dict[int, dict[str, float]]],
    our_replay_csv: str | Path,
) -> dict[str, dict[int, dict[str, float]]]:
    """Add MYWF fixed-checkpoint metrics without mutating baseline results."""
    combined = dict(external)
    if "Ours" in combined:
        raise ValueError("external results already contain Ours")
    combined["Ours"] = load_our_fixed_metrics(our_replay_csv)
    return combined


def _write_checkpoint_comparison(
    path: str | Path,
    results: dict[str, dict[int, dict[str, float]]],
) -> None:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Output exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        name: {str(checkpoint): metrics for checkpoint, metrics in model.items()}
        for name, model in results.items()
    }
    with atomic_file(path) as staging:
        staging.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

def cmd_train(args):
    """Train the main early-stop model."""
    config = dict(DEFAULT_CONFIG)
    config["source_path"] = args.source or tempo_pair_source(args.dataset)
    config["feature_type"] = "wtcm"
    config["seed"] = seed_from_args(args)
    for argument, key in (("epochs", "epochs"), ("batch_size", "batch_size"),
                          ("num_workers", "num_workers"), ("epsilon", "max_accuracy_drop")):
        value = getattr(args, argument, None)
        if value is not None:
            config[key] = value
    if args.lambda_early is not None:
        config["lambda_early"] = args.lambda_early
    if args.alpha_aux is not None:
        config["alpha_aux"] = args.alpha_aux
    if args.no_expected_ce:
        config["expected_ce_weight"] = 0.0
    
    output = Path(args.output or "runs/main")
    dev = resolve_device(args.device)
    print(f"Training with config: {json.dumps({k: v for k, v in config.items() if not k.startswith('_')}, indent=2)}")
    result = train_and_calibrate(config, output, dev)
    print(f"Training complete: {result}")


def cmd_replay(args):
    """Replay trained model on test set."""
    dev = resolve_device(args.device)
    result = replay_on_test(
        args.run_dir, args.output or (Path(args.run_dir) / "replay"),
        dev, args.batch_size if args.batch_size is not None else 128,
        args.num_workers if args.num_workers is not None else 4,
    )
    print(f"Replay complete: {result}")


def cmd_baseline_train(args):
    """Train all or a specific baseline model."""
    models = [args.model] if args.model else list(BASELINE_CONFIGS.keys())
    source = Path(getattr(args, "source", DEFAULT_CONFIG["source_path"]))
    seed = int(getattr(args, "seed", DEFAULT_CONFIG["seed"]))
    X, y = load_cw_data(source)
    splits = splits_for_source(source, y, seed)
    for name in models:
        base = Path(
            args.output
            or "runs/baselines"
        )
        out = base / name
        if out.exists():
            print(f"Skipping {name} (already exists: {out})")
            continue
        print(f"Training {name}...")
        train_baseline(
            name,
            X,
            y,
            splits.train_idx,
            splits.model_val_idx,
            out,
            resolve_device(args.device),
            epochs=args.epochs or 15,
            seed=seed,
        )
        print(f"  → {out}")


def evaluate_external_baselines(args):
    """Evaluate external baselines and return their checkpoint metrics."""
    models = [args.model] if args.model else list(BASELINE_CONFIGS.keys())
    source = Path(getattr(args, "source", DEFAULT_CONFIG["source_path"]))
    seed = int(getattr(args, "seed", DEFAULT_CONFIG["seed"]))
    X, y = load_cw_data(source)
    splits = splits_for_source(source, y, seed)
    all_results = {}
    for name in models:
        model_path = (
            Path(
                args.model_dir
                or (
                    "runs/baselines"
                )
            )
            / name
            / "best_model.pt"
        )
        if not model_path.is_file():
            print(f"Warning: {model_path} not found, skipping {name}")
            continue
        print(f"Evaluating {name}...")
        results = eval_baseline_at_checkpoints(
            name, model_path, X, y, splits.test_idx, resolve_device(args.device),
            expected_training_regime=CYCLIC_FIXED_CHECKPOINT_REGIME,
        )
        all_results[name] = results
        for cp in PACKET_CHECKPOINTS:
            m = results[cp]
            print(f"  {cp:5d} pkts: acc={m['accuracy']:.4f}  f1={m['macro_f1']:.4f}")

    return all_results


def cmd_baseline_eval(args):
    """Evaluate external baseline(s) at all 9 fixed checkpoints."""
    all_results = evaluate_external_baselines(args)
    out = Path(args.output or "results/baseline_comparison.json")
    _write_checkpoint_comparison(out, all_results)
    print(f"Results saved to {out}")




def cmd_timing_e2e(args):
    """Measure end-to-end computation over one frozen CW test set."""
    if not args.our_run:
        raise ValueError("timing-e2e requires --our-run for the shared test set")
    output = Path(args.output or "results/end_to_end_timing.json")
    if output.exists():
        raise FileExistsError(f"Timing output already exists: {output}")
    if args.models:
        baseline_names = tuple(args.models)
    elif args.all_baselines:
        baseline_names = tuple(BASELINE_CONFIGS.keys())
    else:
        baseline_names = ()
    if args.baseline_only and not baseline_names:
        raise ValueError("--baseline-only requires --models or --all-baselines")

    results = measure_end_to_end_suite(
        our_run=args.our_run,
        baseline_names=baseline_names,
        baseline_dir=args.baseline_dir,
        include_ours=not args.baseline_only,
        device=resolve_device(args.device),
        batch_size=args.batch_size,
        warmup_passes=args.warmup_passes,
        repeats=args.repeats,
        precision=args.precision,
        baseline_packets=args.baseline_packets,
    )
    with atomic_file(output) as staging:
        staging.write_text(
            json.dumps(results, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    for model_name, metrics in results.items():
        print(
            f"{model_name}: end-to-end={metrics['mean_total_seconds']:.3f}"
            f"±{metrics['std_total_seconds']:.3f}s, "
            f"throughput={metrics['throughput_flows_per_second']:.1f} "
            f"flows/s, test={metrics['test_samples']}"
        )
    print(f"End-to-end timing results saved to {output}")


# ---------------------------------------------------------------------------
# Experiment commands
# ---------------------------------------------------------------------------

def cmd_fixed_checkpoints(args):
    """3.2: Fixed absolute packet checkpoint table."""
    run_dir = Path(args.run_dir or "runs/main")
    dev = resolve_device(args.device)
    if not (run_dir / "best_model.pt").is_file():
        print(f"Error: {run_dir} does not contain trained model. Run 'train' first.")
        sys.exit(1)

    print("Running fixed-checkpoint evaluation...")
    replay_dir = replay_on_test(run_dir, args.output or "runs/replay", dev,
                                args.batch_size or 128, args.num_workers or 4)
    print(f"Fixed checkpoint results: {replay_dir / 'fixed_packet_metrics.csv'}")


def cmd_ablate_loss(args):
    """Retrain the CW model with one loss term removed at a time."""
    dev = resolve_device(args.device)
    variants = [
        ("full", {}),                                     # Full method
        ("no_expected_ce", {"expected_ce_weight": 0.0}),  # Remove Expected-CE
        ("no_aux_ce", {"alpha_aux": 0.0}),                # Remove Aux-CE
        ("no_early_cost", {"lambda_early": 0.0}),         # Remove Early-Cost
    ]
    for name, overrides in variants:
        config = dict(DEFAULT_CONFIG)
        config["seed"] = seed_from_args(args)
        config["source_path"] = args.source or tempo_pair_source("CW")
        config["feature_type"] = "wtcm"
        config.update(overrides)
        out = Path(args.output or "runs/ablations") / name
        if out.exists():
            print(f"Skipping {name} (exists: {out})")
            continue
        print(f"\n=== Ablation: {name} ===")
        train_and_calibrate(config, out, dev)
        # Replay
        replay_on_test(out, out / "replay", dev, 128, 4)
        print(f"  Done: {out}")


def cmd_sweep_epsilon(args):
    """Recalibrate the same frozen CW model at different risk budgets."""
    dev = resolve_device(args.device)
    base_run = Path(args.base_run)
    if not (base_run / "best_model.pt").is_file():
        print(f"Error: base model not found at {base_run}. Train Tempo first.")
        sys.exit(1)

    for eps in args.epsilons:
        out = Path(args.output or "runs/sensitivity_epsilon") / f"epsilon_{eps:.2f}"
        if out.exists():
            print(f"Skipping epsilon={eps} (exists: {out})")
            continue
        print(f"\n=== epsilon = {eps} ===")
        recalibrate_run(base_run, out, eps, dev, 128, 4)
        replay_on_test(out, out / "replay", dev, 128, 4)
        print(f"  Done: {out}")


def cmd_compare_selection(args):
    """Compare empirical mean and risk UCB on the same frozen StopHead scores."""
    result = run_selection_comparison(
        run_dir=args.run_dir, output_dir=args.output, source=args.source,
        device=resolve_device(args.device), epsilons=args.epsilons,
        calibration_fractions=args.calibration_fractions, repeats=args.repeats,
        confidence=args.confidence, seed=args.seed,
        batch_size=args.batch_size, num_workers=args.num_workers,
    )
    print(f"Same-model same-score selection comparison complete: {result}")


def cmd_compare_baselines(args):
    """7.2: Compare external baselines with MYWF at 9 checkpoints."""
    external = evaluate_external_baselines(args)
    combined = combine_comparison_results(external, args.our_replay)
    out = Path(args.output or "results/checkpoint_comparison.json")
    _write_checkpoint_comparison(out, combined)
    print(f"Results saved to {out}")


def cmd_train_holmes(args):
    """Run Holmes with the exact MYWF train/validation/test split."""
    import os

    dataset_name = args.dataset_name
    if Path(dataset_name).name != dataset_name:
        raise ValueError("dataset-name must be a single directory name")
    holmes_root = Path("Holmes")
    seed = seed_from_args(args)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(holmes_root.resolve())
    env["PYTHONHASHSEED"] = str(seed)
    dev_arg = resolve_device(args.device)
    source = Path(getattr(args, "source", DEFAULT_CONFIG["source_path"]))
    with np.load(source, allow_pickle=False) as data:
        y = np.asarray(data["y"], dtype=np.int64)
    splits = splits_for_source(source, y, seed)
    prepare_holmes_splits(
        source,
        splits,
        holmes_root / "datasets" / dataset_name,
    )

    def command(module, *extra):
        argv = [
            sys.executable,
            "-m",
            module,
            "--dataset",
            dataset_name,
            *extra,
        ]
        if module in {
            "exp.train",
            "exp.test",
            "exp.data_analysis.feature_attr",
            "exp.data_analysis.spatial_analysis",
            "exp.dataset_process.data_augmentation",
        }:
            argv.extend(("--seed", str(seed)))
        return argv

    commands = [
        ("1. temporal_extractor train", command(
            "exp.data_analysis.temporal_extractor", "--seq_len", "3000", "--in_file", "train"
        )),
        ("2. temporal_extractor valid", command(
            "exp.data_analysis.temporal_extractor", "--seq_len", "3000", "--in_file", "valid"
        )),
        ("3. train RF", command(
            "exp.train", "--device", dev_arg, "--model", "RF", "--feature", "TAM",
            "--seq_len", "1000", "--train_file", "temporal_train", "--valid_file",
            "temporal_valid", "--train_epochs", "15", "--batch_size", "128",
            "--learning_rate", "5e-4", "--optimizer", "Adam", "--eval_metrics",
            "Accuracy", "Precision", "Recall", "F1-score", "--save_metric", "F1-score",
            "--save_name", "temporal"
        )),
        ("4. feature_attr", command(
            "exp.data_analysis.feature_attr", "--device", dev_arg, "--model", "RF",
            "--in_file", "temporal_valid", "--feature", "TAM", "--seq_len", "1000",
            "--save_name", "temporal", "--attr_method", "DeepLiftShap",
            "--input_batch_size", "1", "--baseline_batch_size", "8"
        )),
        ("5. data_augmentation train", command(
            "exp.dataset_process.data_augmentation", "--model", "RF", "--in_file", "train",
            "--attr_method", "DeepLiftShap"
        )),
        ("6. data_augmentation valid", command(
            "exp.dataset_process.data_augmentation", "--model", "RF", "--in_file", "valid",
            "--attr_method", "DeepLiftShap"
        )),
        ("7. gen_taf aug_train", command(
            "exp.dataset_process.gen_taf", "--seq_len", "3000", "--in_file", "aug_train"
        )),
        ("8. gen_taf aug_valid", command(
            "exp.dataset_process.gen_taf", "--seq_len", "3000", "--in_file", "aug_valid"
        )),
        ("9. gen_taf test", command(
            "exp.dataset_process.gen_taf", "--seq_len", "3000", "--in_file", "test"
        )),
        ("10. train Holmes", command(
            "exp.train", "--device", dev_arg, "--model", "Holmes", "--feature", "TAF",
            "--seq_len", "2000", "--train_file", "taf_aug_train", "--valid_file",
            "taf_aug_valid", "--train_epochs", str(args.epochs), "--batch_size", "128",
            "--learning_rate", "5e-4", "--loss", "SupConLoss", "--optimizer", "AdamW",
            "--eval_metrics", "Accuracy", "Precision", "Recall", "F1-score", "--save_metric",
            "F1-score", "--save_name", "max_f1"
        )),
        ("11. spatial_analysis", command(
            "exp.data_analysis.spatial_analysis", "--device", dev_arg, "--model", "Holmes",
            "--valid_file", "taf_aug_valid", "--feature", "TAF", "--seq_len", "2000",
            "--batch_size", "128", "--save_name", "max_f1"
        )),
        ("12. full-flow test", command(
            "exp.test", "--device", dev_arg, "--model", "Holmes", "--valid_file",
            "taf_aug_valid", "--test_file", "taf_test", "--feature", "TAF", "--seq_len",
            "2000", "--batch_size", "128", "--eval_method", "Holmes", "--eval_metrics",
            "Accuracy", "Precision", "Recall", "F1-score", "--load_name", "max_f1",
            "--result_file", "result"
        )),
    ]
    run_holmes_commands(commands, holmes_root, env)
    print(f"\nHolmes pipeline complete for {dataset_name}.")
    print(
        "Checkpoint evaluation: "
        f"python run.py eval-holmes --source {source} "
        f"--dataset-name {dataset_name} --seed {seed} --device {dev_arg}"
    )


def cmd_eval_holmes(args):
    """Evaluate Holmes at all checkpoints with its official spatial classifier."""
    source = Path(getattr(args, "source", DEFAULT_CONFIG["source_path"]))
    X, y = load_cw_data(source)
    splits = splits_for_source(source, y, seed_from_args(args))
    dataset_dir = Path("Holmes/datasets") / args.dataset_name
    if not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"Aligned Holmes dataset not found: {dataset_dir}; run train-holmes first"
        )
    prepare_holmes_splits(source, splits, dataset_dir)
    model_path = Path(args.model_path or (
        Path("Holmes/checkpoints") / args.dataset_name / "Holmes/max_f1.pth"
    ))
    spatial_path = Path(args.spatial_path or (
        Path("Holmes/checkpoints") / args.dataset_name / "Holmes/spatial_distribution.npz"
    ))
    results = evaluate_holmes_checkpoints(
        model_path,
        spatial_path,
        X,
        y,
        splits.test_idx,
        resolve_device(args.device),
        args.batch_size,
    )
    output = Path(args.output or (
        Path("runs/holmes_checkpoints")
    ))
    save_holmes_checkpoint_results(
        output,
        results,
        {
            "dataset_name": args.dataset_name,
            "source_path": str(source.resolve()),
            "model_path": str(model_path.resolve()),
            "spatial_path": str(spatial_path.resolve()),
            "split_fingerprint": splits.fingerprint(),
            "test_count": int(len(splits.test_idx)),
            "feature_protocol": "Holmes process_TAF interval=40 max_len=2000",
            "classifier_protocol": "radius-adjusted cosine centroid",
        },
    )
    print("\nHolmes checkpoint results:")
    for cp in PACKET_CHECKPOINTS:
        m = results[cp]
        print(f"  {cp:5d} pkts: acc={m['accuracy']:.4f}  p={m['macro_precision']:.4f}  "
              f"r={m['macro_recall']:.4f}  f1={m['macro_f1']:.4f}")
    print(f"Results saved to {output}")


# ---------------------------------------------------------------------------
# Open-world experiment commands
# ---------------------------------------------------------------------------

def _openworld_source(args) -> Path:
    source = Path(args.source or dataset_source("OW"))
    if not source.is_file():
        raise FileNotFoundError(source)
    return source


def cmd_openworld_train(args):
    """Train and calibrate Tempo with the additional unmonitored class."""
    config = dict(KPLUSONE_DEFAULTS)
    config["source_path"] = args.source or tempo_pair_source("OW")
    config["seed"] = seed_from_args(args)
    for argument, key in (("epochs", "epochs"), ("batch_size", "batch_size"),
                          ("num_workers", "num_workers"), ("epsilon", "max_accuracy_drop")):
        value = getattr(args, argument, None)
        if value is not None:
            config[key] = value
    output = Path(args.output or "runs/openworld/ours_kplusone")
    result = train_and_calibrate_kplusone(config, output, resolve_device(args.device))
    print(f"Open-world training complete: {result}")


def cmd_openworld_recalibrate(args):
    """Recalibrate the frozen K+1 predictor at a different risk budget."""
    result = recalibrate_kplusone_run(
        base_run=args.run_dir, output_dir=args.output,
        max_accuracy_drop=args.epsilon, device=resolve_device(args.device),
        batch_size=args.batch_size, num_workers=args.num_workers,
    )
    print(f"Open-world recalibration complete: {result}")


def cmd_openworld_replay(args):
    """Evaluate the frozen K+1 policy on the selected evaluation split."""
    role = args.evaluation_role
    output = Path(args.output or Path(args.run_dir) / ("replay" if role == "test" else "calibration_audit"))
    result = replay_kplusone_on_test(
        args.run_dir, output, resolve_device(args.device),
        args.batch_size, args.num_workers, args.base_ratio, evaluation_role=role,
    )
    print(f"Open-world replay complete: {result}")


def cmd_openworld_baseline_train(args):
    """Train unchanged external baselines as a 96-class K+1 task."""
    source = _openworld_source(args)
    X, y = load_ow_data(source)
    seed = seed_from_args(args)
    splits = openworld_splits_for_source(source, y, seed)
    output = Path(
        args.output
        or (
            "runs/openworld/baselines"
        )
    )
    result = train_openworld_baselines(
        args.model,
        X,
        y,
        splits,
        output,
        resolve_device(args.device),
        args.epochs,
        sha256_file(source),
        seed=seed,
    )
    print(f"Open-world baseline training complete: {result}")


def cmd_openworld_baseline_eval(args):
    """Evaluate frozen K+1 baselines on the shared combined test role."""
    source = _openworld_source(args)
    X, y = load_ow_data(source)
    splits = openworld_splits_for_source(source, y, seed_from_args(args))
    training_dir = Path(
        args.training_dir
        or (
            "runs/openworld/baselines"
        )
    )
    output = Path(
        args.output
        or (
            "runs/openworld/baseline_eval"
        )
    )
    result = evaluate_openworld_baselines(
        args.model,
        training_dir,
        X,
        y,
        splits,
        output,
        resolve_device(args.device),
        source,
        expected_training_regime=CYCLIC_FIXED_CHECKPOINT_REGIME,
        base_ratio=args.base_ratio,
    )
    print(f"Open-world baseline evaluation complete: {result}")


def cmd_openworld_holmes_prepare(args):
    """Prepare aligned Holmes roles and print its official training pipeline."""
    source = _openworld_source(args)
    with np.load(source, allow_pickle=False) as data:
        y = np.asarray(data["y"], dtype=np.int64)
    splits = openworld_splits_for_source(source, y, seed_from_args(args))
    holmes_root = Path(args.holmes_root)
    output = holmes_root / "datasets" / args.dataset_name
    products = prepare_openworld_holmes_data(source, splits, output)
    commands = openworld_holmes_commands(
        args.dataset_name,
        resolve_device(args.device),
        args.epochs,
        seed=seed_from_args(args),
    )
    print("Holmes aligned files:")
    for name, path in products.items():
        print(f"  {name}: {path}")
    print(f"\nRun the following commands from {holmes_root.resolve()}:")
    try:
        from shlex import join as join_command
    except ImportError:
        join_command = lambda values: " ".join(values)
    for step, argv in commands:
        print(f"\n# {step}\n{join_command(argv)}")


def cmd_openworld_holmes_eval(args):
    """Evaluate Holmes' official open-world spatial rule at nine checkpoints."""
    source = _openworld_source(args)
    X, y = load_ow_data(source)
    splits = openworld_splits_for_source(source, y, seed_from_args(args))
    dataset_dir = Path(args.holmes_root) / "datasets" / args.dataset_name
    contract_path = dataset_dir / "split_contract.json"
    if not contract_path.is_file():
        raise FileNotFoundError(
            f"Holmes shared split contract is missing: {contract_path}"
        )
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    validate_holmes_openworld_contract(contract)
    if contract.get("split_fingerprint") != splits.fingerprint():
        raise ValueError("Holmes split fingerprint does not match OW source")
    verify_source_sha256(source, contract["source_sha256"])
    model_path = Path(
        args.model_path
        or Path(args.holmes_root)
        / "checkpoints"
        / args.dataset_name
        / "Holmes"
        / "max_f1.pth"
    )
    spatial_path = Path(
        args.spatial_path
        or Path(args.holmes_root)
        / "checkpoints"
        / args.dataset_name
        / "Holmes"
        / "spatial_distribution.npz"
    )
    output = Path(args.output or "runs/openworld/holmes_eval")
    result = evaluate_holmes_openworld_checkpoints(
        model_path,
        spatial_path,
        X,
        y,
        np.sort(
            np.concatenate(
                (splits.known_test_idx, splits.unknown_test_idx)
            )
        ),
        output,
        splits.fingerprint(),
        contract["source_sha256"],
        resolve_device(args.device),
        args.batch_size,
        args.base_ratio,
    )
    print(f"Holmes open-world evaluation complete: {result}")


def cmd_openworld_compare(args):
    """Strictly aggregate main, K+1 baseline, and Holmes OW tables."""
    result = compare_openworld_results(
        args.ours,
        args.baseline_dir,
        args.holmes,
        args.output or "results/openworld_checkpoint_comparison",
    )
    print(f"Open-world comparison complete: {result}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Tempo offline paper experiments",
    )
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("train", help="Train Tempo with WTCM on CW or defended traffic")
    p.add_argument("--dataset", choices=["CW", "FRONT", "WTF-PAD"], default="CW")
    p.add_argument("--source", help="Override the prepared WTCM-pair archive")
    p.add_argument("--output")
    p.add_argument("--device", default="auto")
    p.add_argument("--lambda-early", type=float)
    p.add_argument("--alpha-aux", type=float)
    p.add_argument("--no-expected-ce", action="store_true")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--epsilon", type=float, help="net error-increase budget for calibration")
    add_seed_argument(p)

    p = sub.add_parser('compare-selection', help='Paired empirical-mean vs UCB selection on frozen StopHead scores')
    p.add_argument('--run-dir', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--source')
    p.add_argument('--epsilons', nargs='+', type=float, default=[.01,.02,.03,.04,.05,.10])
    p.add_argument('--calibration-fractions', nargs='+', type=float, default=[1.,.5,.25])
    p.add_argument('--repeats', type=int, default=200)
    p.add_argument('--confidence', type=float, default=.95)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--num-workers', type=int, default=2)
    p.add_argument('--device', default='auto')
    add_seed_argument(p)

    p = sub.add_parser("replay", help="Evaluate on test set")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--output")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--num-workers", type=int)

    p = sub.add_parser("baseline-train", help="Train baseline models")
    p.add_argument("--source", default=DEFAULT_CONFIG["source_path"])
    add_seed_argument(p)
    p.add_argument("--model", help="Specific model name (default: all)")
    p.add_argument("--output")
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int)

    p = sub.add_parser("baseline-eval", help="Evaluate baselines at checkpoints")
    p.add_argument("--source", default=DEFAULT_CONFIG["source_path"])
    add_seed_argument(p)
    p.add_argument("--model")
    p.add_argument("--model-dir")
    p.add_argument("--output")
    p.add_argument("--device", default="auto")

    p = sub.add_parser(
        "timing-e2e", help="Measure raw-trace end-to-end shared-test time"
    )
    p.add_argument("--our-run")
    p.add_argument("--models", nargs="+")
    p.add_argument("--all-baselines", action="store_true")
    p.add_argument("--baseline-only", action="store_true")
    p.add_argument("--baseline-dir")
    p.add_argument("--precision", choices=("fp32", "amp"), default="fp32")
    p.add_argument("--baseline-packets", type=int, default=10000,
                   help="fixed collection budget for baselines; report alongside accuracy")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--warmup-passes", type=int, default=1)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--output")
    p.add_argument("--device", default="auto")

    p = sub.add_parser("fixed-checkpoints", help="3.2 Fixed checkpoint table")
    p.add_argument("--run-dir")
    p.add_argument("--output")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--num-workers", type=int)

    p = sub.add_parser("ablate-loss", help="CW loss-term ablation")
    p.add_argument("--source", help="Override the prepared CW WTCM-pair archive")
    p.add_argument("--output")
    p.add_argument("--device", default="auto")
    add_seed_argument(p)

    p = sub.add_parser("sweep-epsilon", help="CW risk-budget sweep")
    p.add_argument("--base-run", required=True)
    p.add_argument("--epsilons", nargs="+", type=float, default=[.01,.02,.03,.04,.05,.10])
    p.add_argument("--output")
    p.add_argument("--device", default="auto")

    p = sub.add_parser("compare-baselines", help="7.2 Baseline comparison")
    p.add_argument("--source", default=DEFAULT_CONFIG["source_path"])
    add_seed_argument(p)
    p.add_argument("--model")
    p.add_argument("--model-dir")
    p.add_argument(
        "--our-replay",
        required=True,
        help="Path to MYWF replay/fixed_packet_metrics.csv",
    )
    p.add_argument("--output")
    p.add_argument("--device", default="auto")

    p = sub.add_parser("train-holmes", help="Run aligned official Holmes pipeline")
    p.add_argument("--source", default=DEFAULT_CONFIG["source_path"])
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--dataset-name", default="CW_Tempo")
    add_seed_argument(p)

    p = sub.add_parser(
        "eval-holmes",
        help="Evaluate Holmes at all checkpoints (official spatial classifier)",
    )
    p.add_argument("--source", default=DEFAULT_CONFIG["source_path"])
    p.add_argument("--dataset-name", default="CW_Tempo")
    p.add_argument("--model-path")
    p.add_argument("--spatial-path")
    p.add_argument("--output")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default="auto")
    add_seed_argument(p)

    p = sub.add_parser("openworld-train", help="Train the 96-class Tempo WTCM model")
    p.add_argument("--source", help="Override the prepared OW WTCM-pair archive")
    p.add_argument("--output", "--output-dir", dest="output")
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--epsilon", type=float, help="net error-increase budget over all OW visits")
    add_seed_argument(p)

    p = sub.add_parser('openworld-recalibrate', help='Recalibrate the frozen 96-class Tempo model')
    p.add_argument('--run-dir', required=True)
    p.add_argument('--output', '--output-dir', dest='output', required=True)
    p.add_argument('--epsilon', type=float, required=True)
    p.add_argument('--device', default='auto')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--num-workers', type=int, default=2)

    p = sub.add_parser(
        "openworld-replay",
        help="Evaluate the frozen 96-class Tempo policy",
    )
    p.add_argument("--run-dir", required=True)
    p.add_argument("--output", "--output-dir", dest="output")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--base-ratio", type=float, default=5.0)
    p.add_argument(
        "--evaluation-role",
        choices=("test", "calibration"),
        default="test",
        help=(
            "Evaluate untouched test rows or audit the fully frozen policy "
            "on calibration rows"
        ),
    )

    p = sub.add_parser(
        "openworld-baseline-train",
        help="Train unchanged external baseline(s) as 96-class K+1",
    )
    p.add_argument("--source", default=dataset_source("OW"))
    p.add_argument("--model", choices=list(BASELINE_CONFIGS))
    p.add_argument("--output", "--output-dir", dest="output")
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=15)
    add_seed_argument(p)

    p = sub.add_parser(
        "openworld-baseline-eval",
        help="Evaluate frozen K+1 baseline(s) at nine checkpoints",
    )
    p.add_argument("--source", default=dataset_source("OW"))
    p.add_argument("--model", choices=list(BASELINE_CONFIGS))
    p.add_argument("--training-dir")
    p.add_argument("--output", "--output-dir", dest="output")
    p.add_argument("--device", default="auto")
    p.add_argument("--base-ratio", type=float, default=5.0)
    add_seed_argument(p)

    p = sub.add_parser(
        "openworld-holmes-prepare",
        help="Prepare shared OW roles and print official Holmes commands",
    )
    p.add_argument("--source", default=dataset_source("OW"))
    p.add_argument("--dataset-name", default="OW_Tempo")
    p.add_argument("--holmes-root", default="Holmes")
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=15)
    add_seed_argument(p)

    p = sub.add_parser(
        "openworld-holmes-eval",
        help="Evaluate Holmes official OW spatial rejection at nine checkpoints",
    )
    p.add_argument("--source", default=dataset_source("OW"))
    p.add_argument("--dataset-name", default="OW_Tempo")
    p.add_argument("--holmes-root", default="Holmes")
    p.add_argument("--model-path")
    p.add_argument("--spatial-path")
    p.add_argument("--output", "--output-dir", dest="output")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default="auto")
    p.add_argument("--base-ratio", type=float, default=5.0)
    add_seed_argument(p)

    p = sub.add_parser(
        "openworld-compare",
        help="Aggregate matching main, baseline, and Holmes OW results",
    )
    p.add_argument("--ours", required=True)
    p.add_argument(
        "--baseline-dir", action="append", required=True,
        help="One baseline evaluation directory; repeat for more models",
    )
    p.add_argument("--holmes", required=True)
    p.add_argument("--output", "--output-dir", dest="output")

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return

    cmds = {
        "train": cmd_train,
        "replay": cmd_replay,
        "baseline-train": cmd_baseline_train,
        "baseline-eval": cmd_baseline_eval,
        "timing-e2e": cmd_timing_e2e,
        "fixed-checkpoints": cmd_fixed_checkpoints,
        "ablate-loss": cmd_ablate_loss,
        "sweep-epsilon": cmd_sweep_epsilon,
        "compare-selection": cmd_compare_selection,
        "compare-baselines": cmd_compare_baselines,
        "train-holmes": cmd_train_holmes,
        "eval-holmes": cmd_eval_holmes,
        "openworld-train": cmd_openworld_train,
        "openworld-recalibrate": cmd_openworld_recalibrate,
        "openworld-replay": cmd_openworld_replay,
        "openworld-baseline-train": cmd_openworld_baseline_train,
        "openworld-baseline-eval": cmd_openworld_baseline_eval,
        "openworld-holmes-prepare": cmd_openworld_holmes_prepare,
        "openworld-holmes-eval": cmd_openworld_holmes_eval,
        "openworld-compare": cmd_openworld_compare,
    }
    cmds[args.command](args)


if __name__ == "__main__":
    main()
