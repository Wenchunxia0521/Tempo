"""Adapter for Holmes' official open-world spatial rejection protocol."""
from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

from mywf.data import PACKET_CHECKPOINTS
from mywf.holmes import (
    _enable_holmes_imports,
    build_holmes_prefix_taf,
    load_spatial_distribution,
)
from mywf.openworld.baseline import save_fixed_metrics
from mywf.openworld.data import (
    OpenWorldSplits,
    combined_indices,
    map_unknown_label,
)
from mywf.openworld.metrics import openworld_metrics
from mywf.utils import (
    DEFAULT_SEED,
    atomic_output_directory,
    canonical_json_sha256,
    sha256_file,
    write_json,
)


OFFICIAL_OPEN_THRESHOLD = 1e-2
MONITORED_CLASS_COUNT = 95
UNKNOWN_CLASS = 95
HOLMES_OPENWORLD_PROTOCOL = "monitored_only_spatial_rejection"


def validate_holmes_openworld_contract(
    contract: Mapping[str, Any],
) -> None:
    """Reject datasets prepared with a K+1 Holmes training protocol."""
    if (
        contract.get("protocol") != HOLMES_OPENWORLD_PROTOCOL
        or contract.get("training_class_count") != MONITORED_CLASS_COUNT
        or contract.get("unknown_training_samples") != 0
    ):
        raise ValueError(
            "Holmes open-world evaluation requires a monitored-only "
            "training contract with 95 classes and no unknown training "
            "samples; rerun openworld-holmes-prepare"
        )


def _write_holmes_split(
    source_path: Path, output_path: Path, indices: np.ndarray
) -> None:
    _enable_holmes_imports()
    from exp.dataset_process.dataset_split import write_split

    write_split(source_path, output_path, indices, progress=True)


def prepare_openworld_holmes_data(
    source_path: str | Path,
    splits: OpenWorldSplits,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Publish monitored-only Holmes training roles and the combined test."""
    source = Path(source_path)
    destination = Path(output_dir)
    if not source.is_file():
        raise FileNotFoundError(source)
    if destination.exists():
        raise FileExistsError(f"Output exists: {destination}")
    _enable_holmes_imports()
    from WFlib.tools.npz_io import read_member_metadata

    x_metadata = read_member_metadata(source, "X")
    with np.load(source, allow_pickle=False) as data:
        if "y" not in data:
            raise ValueError("OW.npz must contain X and y")
        y = np.asarray(data["y"], dtype=np.int64)
    row_count = int(x_metadata.shape[0])
    if row_count != len(y) or not np.array_equal(
        np.unique(y), np.arange(96, dtype=np.int64)
    ):
        raise ValueError("Holmes OW source must cover exactly labels 0..95")

    roles = {
        "train": np.asarray(splits.known_train_idx, dtype=np.int64),
        "valid": np.asarray(splits.known_model_val_idx, dtype=np.int64),
        "calibration": np.asarray(
            splits.known_calibration_idx, dtype=np.int64
        ),
        "test": combined_indices(splits, "test"),
    }
    published = np.concatenate(list(roles.values()))
    if len(published) != len(np.unique(published)):
        raise ValueError("Holmes published roles must not overlap")
    for name in ("train", "valid", "calibration"):
        if not np.array_equal(
            np.unique(y[roles[name]]), np.arange(MONITORED_CLASS_COUNT)
        ):
            raise ValueError(
                f"Holmes {name} role must contain only all 95 monitored labels"
            )
    if not np.array_equal(np.unique(y[roles["test"]]), np.arange(96)):
        raise ValueError("Holmes test role must contain labels 0..95")

    source_hash = sha256_file(source)
    with atomic_output_directory(destination) as staging:
        for name, indices in roles.items():
            _write_holmes_split(
                source, staging / f"{name}.npz", indices
            )
        write_json(
            staging / "split_contract.json",
            {
                "protocol": HOLMES_OPENWORLD_PROTOCOL,
                "training_class_count": MONITORED_CLASS_COUNT,
                "unknown_training_samples": 0,
                "unknown_output_label": UNKNOWN_CLASS,
                "source_path": str(source.resolve()),
                "source_sha256": source_hash,
                "split_fingerprint": splits.fingerprint(),
                "roles": {
                    name: {
                        "count": int(len(indices)),
                        "label_space": (
                            "known_and_unknown"
                            if name == "test"
                            else "monitored_only"
                        ),
                        "fingerprint": canonical_json_sha256(
                            indices.tolist()
                        ),
                    }
                    for name, indices in roles.items()
                },
                "status": "complete",
            },
        )
    return {
        name: destination / f"{name}.npz" for name in roles
    }


def openworld_holmes_commands(
    dataset_name: str,
    device: str,
    epochs: int,
    seed: int = DEFAULT_SEED,
    python_executable: str | None = None,
) -> list[tuple[str, list[str]]]:
    """Return the reproducible official Holmes training command sequence."""
    if (
        not dataset_name
        or any(char.isspace() for char in dataset_name)
        or Path(dataset_name).name != dataset_name
    ):
        raise ValueError("dataset_name must be a non-empty path-safe name")
    if int(epochs) <= 0:
        raise ValueError("epochs must be positive")
    python = python_executable or sys.executable

    def command(module: str, *arguments: str) -> list[str]:
        return [
            python,
            "-m",
            module,
            "--dataset",
            dataset_name,
            *arguments,
        ]

    def seeded_command(module: str, *arguments: str) -> list[str]:
        return command(module, *arguments, "--seed", str(int(seed)))

    return [
        (
            "temporal_extractor train",
            command(
                "exp.data_analysis.temporal_extractor",
                "--seq_len", "3000", "--in_file", "train",
            ),
        ),
        (
            "temporal_extractor valid",
            command(
                "exp.data_analysis.temporal_extractor",
                "--seq_len", "3000", "--in_file", "valid",
            ),
        ),
        (
            "train RF",
            seeded_command(
                "exp.train", "--device", device, "--model", "RF",
                "--feature", "TAM", "--seq_len", "1000",
                "--train_file", "temporal_train", "--valid_file",
                "temporal_valid", "--train_epochs", "15",
                "--batch_size", "128", "--learning_rate", "5e-4",
                "--optimizer", "Adam", "--eval_metrics", "Accuracy",
                "Precision", "Recall", "F1-score", "--save_metric",
                "F1-score", "--save_name", "temporal",
            ),
        ),
        (
            "feature attribution",
            seeded_command(
                "exp.data_analysis.feature_attr", "--device", device,
                "--model", "RF", "--in_file", "temporal_valid",
                "--feature", "TAM", "--seq_len", "1000",
                "--save_name", "temporal", "--attr_method",
                "DeepLiftShap", "--input_batch_size", "1",
                "--baseline_batch_size", "8",
            ),
        ),
        *[
            (
                f"augment {role}",
                seeded_command(
                    "exp.dataset_process.data_augmentation",
                    "--model", "RF", "--in_file", role,
                    "--attr_method", "DeepLiftShap",
                ),
            )
            for role in ("train", "valid", "calibration")
        ],
        *[
            (
                f"generate TAF {role}",
                command(
                    "exp.dataset_process.gen_taf", "--seq_len", "3000",
                    "--in_file", role,
                ),
            )
            for role in (
                "aug_train", "aug_valid", "aug_calibration", "test"
            )
        ],
        (
            "train Holmes",
            seeded_command(
                "exp.train", "--device", device, "--model", "Holmes",
                "--feature", "TAF", "--seq_len", "2000",
                "--train_file", "taf_aug_train", "--valid_file",
                "taf_aug_valid", "--train_epochs", str(int(epochs)),
                "--batch_size", "128", "--learning_rate", "5e-4",
                "--loss", "SupConLoss", "--optimizer", "AdamW",
                "--eval_metrics", "Accuracy", "Precision", "Recall",
                "F1-score", "--save_metric", "F1-score",
                "--save_name", "max_f1",
            ),
        ),
        (
            "fit spatial distribution",
            seeded_command(
                "exp.data_analysis.spatial_analysis", "--device", device,
                "--model", "Holmes", "--valid_file",
                "taf_aug_calibration", "--feature", "TAF",
                "--seq_len", "2000", "--batch_size", "128",
                "--save_name", "max_f1",
            ),
        ),
    ]


def run_openworld_holmes_commands(
    commands: list[tuple[str, list[str]]],
    holmes_root: str | Path,
    seed: int = DEFAULT_SEED,
) -> None:
    """Execute the official pipeline, stopping at the first failed stage."""
    root = Path(holmes_root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    environment = os.environ.copy()
    environment["PYTHONHASHSEED"] = str(int(seed))
    for _, argv in commands:
        subprocess.run(argv, cwd=root, env=environment, check=True)


def predict_holmes_openworld(
    embeddings: np.ndarray,
    centroids: np.ndarray,
    radii: np.ndarray,
    open_threshold: float = OFFICIAL_OPEN_THRESHOLD,
    unknown_class: int = 95,
) -> np.ndarray:
    """Apply Holmes' native radius-adjusted distance and rejection rule."""
    values = np.asarray(embeddings)
    centers = np.asarray(centroids)
    radius_values = np.asarray(radii)
    if values.ndim != 2 or centers.ndim != 2:
        raise ValueError("embeddings and centroids must be two-dimensional")
    if values.shape[1] != centers.shape[1]:
        raise ValueError("embedding dimensions do not match")
    if radius_values.shape != (centers.shape[0],):
        raise ValueError("radius shape does not match centroids")
    if float(open_threshold) < 0:
        raise ValueError("open_threshold must be non-negative")
    adjusted = 1.0 - cosine_similarity(values, centers)
    adjusted -= radius_values[None, :]
    predictions = np.argmin(adjusted, axis=1).astype(np.int64, copy=False)
    predictions[np.min(adjusted, axis=1) > float(open_threshold)] = int(
        unknown_class
    )
    return predictions


def evaluate_holmes_openworld_checkpoint_model(
    model: torch.nn.Module,
    centroids: np.ndarray,
    radii: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    test_idx: np.ndarray,
    device: str | torch.device = "auto",
    batch_size: int = 128,
    open_threshold: float = OFFICIAL_OPEN_THRESHOLD,
    base_ratio: float = 5.0,
) -> dict[int, dict[str, float]]:
    """Evaluate the official Holmes OW decision at all nine checkpoints."""
    if float(open_threshold) != OFFICIAL_OPEN_THRESHOLD:
        raise ValueError("Holmes OW evaluation fixes open_threshold at 1e-2")
    if int(batch_size) <= 0:
        raise ValueError("batch_size must be positive")
    if (
        np.asarray(centroids).shape[0] != MONITORED_CLASS_COUNT
        or np.asarray(radii).shape != (MONITORED_CLASS_COUNT,)
    ):
        raise ValueError(
            "Holmes open-world evaluation requires exactly 95 monitored "
            "centroids and radii"
        )
    indices = np.asarray(test_idx, dtype=np.int64)
    if indices.ndim != 1 or len(indices) == 0:
        raise ValueError("test_idx must be a non-empty vector")
    labels = np.asarray(y, dtype=np.int64)[indices]
    if not np.array_equal(np.unique(labels), np.arange(96)):
        raise ValueError("Holmes test role must contain all labels 0..95")
    dev = torch.device(
        "cuda"
        if device == "auto" and torch.cuda.is_available()
        else "cpu" if device == "auto" else device
    )
    model = model.to(dev)
    model.eval()
    lengths = np.fromiter(
        (
            np.count_nonzero(X[int(index)])
            for index in tqdm(
                indices,
                desc="Indexing Holmes OW flow lengths",
                unit="flow",
                dynamic_ncols=True,
            )
        ),
        dtype=np.int64,
        count=len(indices),
    )
    all_predictions = np.empty(
        (len(indices), len(PACKET_CHECKPOINTS)), dtype=np.int64
    )

    with torch.no_grad():
        for step, checkpoint in enumerate(
            tqdm(
                PACKET_CHECKPOINTS,
                desc="Evaluating Holmes OW checkpoints",
                unit="checkpoint",
                dynamic_ncols=True,
            )
        ):
            current = np.empty(len(indices), dtype=np.int64)
            for start in range(0, len(indices), int(batch_size)):
                stop = min(start + int(batch_size), len(indices))
                batch_indices = indices[start:stop]
                taf = np.stack(
                    [
                        build_holmes_prefix_taf(X[int(index)], checkpoint)
                        for index in batch_indices
                    ]
                )
                embeddings = model(torch.from_numpy(taf).to(dev))
                current[start:stop] = predict_holmes_openworld(
                    embeddings.detach().cpu().numpy(),
                    centroids,
                    radii,
                    open_threshold,
                    UNKNOWN_CLASS,
                )
            if step > 0:
                ended = lengths <= int(PACKET_CHECKPOINTS[step - 1])
                current[ended] = all_predictions[ended, step - 1]
            all_predictions[:, step] = current

    truth = map_unknown_label(labels)
    return {
        int(checkpoint): openworld_metrics(
            truth,
            map_unknown_label(all_predictions[:, step]),
            base_ratio,
        )
        for step, checkpoint in enumerate(PACKET_CHECKPOINTS)
    }


def evaluate_holmes_openworld_checkpoints(
    model_path: str | Path,
    spatial_path: str | Path,
    X: np.ndarray,
    y: np.ndarray,
    test_idx: np.ndarray,
    output_dir: str | Path,
    split_fingerprint: str,
    source_sha256: str,
    device: str | torch.device = "auto",
    batch_size: int = 128,
    base_ratio: float = 5.0,
) -> Path:
    """Load frozen official artifacts and publish standardized OW results."""
    model_source = Path(model_path)
    spatial_source = Path(spatial_path)
    destination = Path(output_dir)
    if not model_source.is_file():
        raise FileNotFoundError(model_source)
    if not spatial_source.is_file():
        raise FileNotFoundError(spatial_source)
    if destination.exists():
        raise FileExistsError(f"Output exists: {destination}")
    centroids, radii = load_spatial_distribution(
        spatial_source, MONITORED_CLASS_COUNT
    )
    _enable_holmes_imports()
    from WFlib.models import Holmes

    model = Holmes(MONITORED_CLASS_COUNT)
    state = torch.load(model_source, map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    results = evaluate_holmes_openworld_checkpoint_model(
        model,
        centroids,
        radii,
        X,
        y,
        test_idx,
        device,
        batch_size,
        OFFICIAL_OPEN_THRESHOLD,
        base_ratio,
    )
    test_indices = np.asarray(test_idx, dtype=np.int64)
    with atomic_output_directory(destination) as staging:
        save_fixed_metrics(
            staging / "fixed_packet_metrics.csv", "Holmes", results
        )
        write_json(
            staging / "run_contract.json",
            {
                "status": "complete",
                "model": "Holmes",
                "scenario": "Open-world",
                "protocol": HOLMES_OPENWORLD_PROTOCOL,
                "training_class_count": MONITORED_CLASS_COUNT,
                "unknown_training_samples": 0,
                "open_threshold": OFFICIAL_OPEN_THRESHOLD,
                "source_sha256": source_sha256,
                "split_fingerprint": split_fingerprint,
                "test_row_fingerprint": canonical_json_sha256(
                    test_indices.tolist()
                ),
                "test_samples": int(len(test_indices)),
                "checkpoints": list(PACKET_CHECKPOINTS),
                "r_precision_base_ratio": float(base_ratio),
                "model_sha256": sha256_file(model_source),
                "spatial_sha256": sha256_file(spatial_source),
            },
        )
    return destination
