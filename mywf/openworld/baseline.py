"""K+1 adapters for the unchanged external website-fingerprinting baselines."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from mywf.baseline import (
    BASELINE_CONFIGS,
    CYCLIC_FIXED_CHECKPOINT_REGIME,
    eval_baseline_at_checkpoints,
    fixed_checkpoint_sampling_contract,
    train_baseline,
)
from mywf.data import PACKET_CHECKPOINTS
from mywf.openworld.data import (
    OpenWorldSplits,
    combined_indices,
    map_unknown_label,
    save_openworld_splits,
    verify_source_sha256,
)
from mywf.openworld.metrics import openworld_metrics
from mywf.utils import (
    atomic_file,
    atomic_output_directory,
    canonical_json_sha256,
    sha256_file,
    write_json,
)


STANDARD_METRIC_FIELDS = (
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "known_classification_accuracy",
    "known_wrong_classification_rate",
    "known_false_reject_rate",
    "unknown_recall",
    "unknown_false_accept_rate",
    "r_precision",
)
VALID_TRAINING_REGIMES = (
    CYCLIC_FIXED_CHECKPOINT_REGIME,
)


def _resolve_contract_regime(
    contract: Mapping[str, object], expected: str
) -> str:
    if expected not in VALID_TRAINING_REGIMES:
        raise ValueError(f"unknown expected training regime: {expected}")
    actual = contract.get("training_regime")
    if actual != expected:
        shown = "missing" if actual is None else repr(actual)
        raise ValueError(
            f"training regime mismatch: expected {expected!r}, got {shown}"
        )
    return str(actual)


def _selected_models(model_name: str | None) -> list[str]:
    if model_name is None:
        return list(BASELINE_CONFIGS)
    if model_name not in BASELINE_CONFIGS:
        raise ValueError(f"unknown baseline: {model_name}")
    return [model_name]


def _validate_k_plus_one_role(
    y: np.ndarray, indices: np.ndarray, role: str
) -> None:
    labels = np.unique(np.asarray(y, dtype=np.int64)[indices])
    if not np.array_equal(labels, np.arange(96, dtype=np.int64)):
        raise ValueError(f"combined {role} must contain all labels 0..95")


def _validate_96_class_checkpoint(path: Path) -> str:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("baseline checkpoint payload must be a dictionary")
    model_config = checkpoint.get("model_config")
    if (
        not isinstance(model_config, dict)
        or int(model_config.get("num_classes", -1)) != 96
    ):
        raise ValueError("baseline checkpoint must declare exactly 96 classes")
    return sha256_file(path)


def baseline_openworld_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    base_ratio: float = 5.0,
) -> dict[str, float]:
    """Map the baseline's semantic unknown class 95 to public label -1."""
    return openworld_metrics(
        map_unknown_label(y_true),
        map_unknown_label(y_pred),
        base_ratio,
    )


def save_fixed_metrics(
    path: str | Path,
    model_name: str,
    results: Mapping[int, Mapping[str, float]],
) -> None:
    expected = tuple(int(value) for value in PACKET_CHECKPOINTS)
    actual = tuple(int(value) for value in results)
    if actual != expected:
        raise ValueError(
            f"checkpoint order mismatch: expected {expected}, got {actual}"
        )
    fieldnames = (
        "model",
        "step_index",
        "checkpoint_packets",
        *STANDARD_METRIC_FIELDS,
    )
    with atomic_file(path) as staging:
        with staging.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for step, checkpoint in enumerate(expected):
                metrics = results[checkpoint]
                missing = [
                    field for field in STANDARD_METRIC_FIELDS
                    if field not in metrics
                ]
                if missing:
                    raise ValueError(
                        f"checkpoint {checkpoint} is missing metrics: {missing}"
                    )
                writer.writerow(
                    {
                        "model": model_name,
                        "step_index": step,
                        "checkpoint_packets": checkpoint,
                        **{
                            field: float(metrics[field])
                            for field in STANDARD_METRIC_FIELDS
                        },
                    }
                )


def train_openworld_baselines(
    model_name: str | None,
    X: np.ndarray,
    y: np.ndarray,
    splits: OpenWorldSplits,
    output_dir: str | Path,
    device: str = "auto",
    epochs: int = 15,
    source_sha256: str | None = None,
    seed: int | None = None,
) -> Path:
    """Train one or all unchanged baselines as a 96-class K+1 task."""
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(f"Output exists: {destination}")
    labels = np.asarray(y, dtype=np.int64)
    if len(X) != len(labels) or not np.array_equal(
        np.unique(labels), np.arange(96, dtype=np.int64)
    ):
        raise ValueError("baseline OW input must cover exactly labels 0..95")
    train_idx = combined_indices(splits, "train")
    val_idx = combined_indices(splits, "model_val")
    _validate_k_plus_one_role(labels, train_idx, "train")
    _validate_k_plus_one_role(labels, val_idx, "model_val")
    models = _selected_models(model_name)
    effective_seed = int(splits.seed if seed is None else seed)
    selected_regime = CYCLIC_FIXED_CHECKPOINT_REGIME

    with atomic_output_directory(destination) as staging:
        save_openworld_splits(staging / "known_unknown_splits.npz", splits)
        for name in models:
            run_dir = train_baseline(
                name,
                X,
                labels,
                train_idx,
                val_idx,
                staging / name,
                device=device,
                epochs=int(epochs),
                seed=effective_seed,
            )
            checkpoint_hash = _validate_96_class_checkpoint(
                run_dir / "best_model.pt"
            )
            write_json(
                run_dir / "openworld_contract.json",
                {
                    "adapter": "k_plus_one",
                    "class_count": 96,
                    "model": name,
                    "source_sha256": source_sha256,
                    "split_fingerprint": splits.fingerprint(),
                    "train_fingerprint": canonical_json_sha256(
                        train_idx.tolist()
                    ),
                    "model_val_fingerprint": canonical_json_sha256(
                        val_idx.tolist()
                    ),
                    "checkpoint_sha256": checkpoint_hash,
                    "epochs": int(epochs),
                    "seed": effective_seed,
                    "split_seed": int(splits.seed),
                    "training_regime": selected_regime,
                    "prefix_sampling": fixed_checkpoint_sampling_contract(
                        BASELINE_CONFIGS[name]["max_len"]
                    ),
                    "status": "complete",
                },
            )
        write_json(
            staging / "run_contract.json",
            {
                "models": models,
                "split_fingerprint": splits.fingerprint(),
                "source_sha256": source_sha256,
                "training_regime": selected_regime,
                "status": "complete",
            },
        )
    return destination


def evaluate_openworld_baselines(
    model_name: str | None,
    training_dir: str | Path,
    X: np.ndarray,
    y: np.ndarray,
    splits: OpenWorldSplits,
    output_dir: str | Path,
    device: str = "auto",
    source_path: str | Path | None = None,
    expected_training_regime: str = CYCLIC_FIXED_CHECKPOINT_REGIME,
    base_ratio: float = 5.0,
) -> Path:
    """Evaluate frozen K+1 baselines on the shared combined OW test rows."""
    source_root = Path(training_dir)
    destination = Path(output_dir)
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    if destination.exists():
        raise FileExistsError(f"Output exists: {destination}")
    if expected_training_regime not in VALID_TRAINING_REGIMES:
        raise ValueError(
            f"unknown expected training regime: {expected_training_regime}"
        )
    root_contract_path = source_root / "run_contract.json"
    if root_contract_path.is_file():
        root_contract = json.loads(
            root_contract_path.read_text(encoding="utf-8")
        )
        if root_contract.get("split_fingerprint") not in (
            None,
            splits.fingerprint(),
        ):
            raise ValueError("training run split fingerprint mismatch")
        _resolve_contract_regime(root_contract, expected_training_regime)
    labels = np.asarray(y, dtype=np.int64)
    if len(X) != len(labels):
        raise ValueError("X and y length mismatch")
    test_idx = combined_indices(splits, "test")
    _validate_k_plus_one_role(labels, test_idx, "test")
    test_fingerprint = canonical_json_sha256(test_idx.tolist())
    models = _selected_models(model_name)

    with atomic_output_directory(destination) as staging:
        for name in models:
            model_dir = source_root / name
            checkpoint = model_dir / "best_model.pt"
            contract_path = model_dir / "openworld_contract.json"
            if not checkpoint.is_file() or not contract_path.is_file():
                raise FileNotFoundError(
                    f"missing trained {name} OW artifacts in {model_dir}"
                )
            contract = json.loads(contract_path.read_text(encoding="utf-8"))
            _resolve_contract_regime(contract, expected_training_regime)
            if contract.get("class_count") != 96:
                raise ValueError(f"{name} checkpoint is not a 96-class model")
            if contract.get("split_fingerprint") != splits.fingerprint():
                raise ValueError(f"{name} split fingerprint mismatch")
            checkpoint_hash = _validate_96_class_checkpoint(checkpoint)
            if checkpoint_hash != contract.get("checkpoint_sha256"):
                raise ValueError(f"{name} checkpoint SHA-256 mismatch")
            if source_path is not None:
                verify_source_sha256(
                    source_path, contract.get("source_sha256")
                )
            results = eval_baseline_at_checkpoints(
                name,
                checkpoint,
                X,
                labels,
                test_idx,
                device,
                metrics_fn=lambda truth, predictions: (
                    baseline_openworld_metrics(
                        truth, predictions, base_ratio
                    )
                ),
                expected_training_regime=expected_training_regime,
            )
            model_output = staging / name
            model_output.mkdir(parents=True)
            save_fixed_metrics(
                model_output / "fixed_packet_metrics.csv", name, results
            )
            write_json(
                model_output / "run_contract.json",
                {
                    "adapter": "k_plus_one",
                    "checkpoints": list(PACKET_CHECKPOINTS),
                    "class_count": 96,
                    "model": name,
                    "source_sha256": contract.get("source_sha256"),
                    "split_fingerprint": splits.fingerprint(),
                    "test_row_fingerprint": test_fingerprint,
                    "test_count": int(len(test_idx)),
                    "public_unknown_label": -1,
                    "training_regime": expected_training_regime,
                    "r_precision_base_ratio": float(base_ratio),
                    "status": "complete",
                },
            )
        write_json(
            staging / "run_contract.json",
            {
                "models": models,
                "checkpoints": list(PACKET_CHECKPOINTS),
                "split_fingerprint": splits.fingerprint(),
                "test_row_fingerprint": test_fingerprint,
                "training_regime": expected_training_regime,
                "r_precision_base_ratio": float(base_ratio),
                "status": "complete",
            },
        )
    return destination
