"""Holmes-compatible split preparation and fixed-checkpoint evaluation."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

from mywf.data import FlowSplits, PACKET_CHECKPOINTS
from mywf.replay import _classification_metrics
from mywf.utils import atomic_output_directory, write_json


HOLMES_RAW_SEQUENCE_LENGTH = 3000


def _holmes_root() -> Path:
    return Path(__file__).resolve().parent.parent / "Holmes"


def _enable_holmes_imports() -> None:
    root = str(_holmes_root())
    if root not in sys.path:
        sys.path.insert(0, root)


def build_holmes_prefix_taf(
    row: np.ndarray,
    packet_limit: int,
    *,
    implementation: str = "fast",
) -> np.ndarray:
    """Encode a signed packet prefix with Holmes' fixed 40 ms TAF grid."""
    if packet_limit <= 0:
        raise ValueError("packet_limit must be greater than zero")
    values = np.asarray(row)
    if values.ndim != 1:
        raise ValueError("Holmes source row must be one-dimensional")
    zero_positions = np.flatnonzero(values == 0)
    if zero_positions.size:
        first_padding = int(zero_positions[0])
        if np.any(values[first_padding:] != 0):
            raise ValueError("Padding zeros must be trailing")
        values = values[:first_padding]
    if values.size == 0:
        raise ValueError("Holmes source row must contain at least one packet")

    prefix = np.asarray(
        values[: min(int(packet_limit), HOLMES_RAW_SEQUENCE_LENGTH)]
    )
    if implementation == "fast":
        from mywf.holmes_taf import process_taf_fast
        taf = process_taf_fast(prefix, interval=40, max_len=2000)
    elif implementation == "reference":
        _enable_holmes_imports()
        from WFlib.tools.data_processor import process_TAF
        _, taf = process_TAF(0, prefix, interval=40, max_len=2000)
    else:
        raise ValueError("TAF implementation must be fast or reference")
    return np.asarray(taf, dtype=np.float32)


def load_spatial_distribution(
    path: str | Path,
    num_classes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Load and validate the centroid/radius classifier used by Holmes."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        if "centroid" not in data or "radius" not in data:
            raise ValueError("spatial distribution needs centroid and radius")
        centroids = np.asarray(data["centroid"], dtype=np.float32)
        radii = np.asarray(data["radius"], dtype=np.float32)
    if centroids.ndim != 2 or centroids.shape[0] != num_classes:
        raise ValueError(
            f"centroid must have shape ({num_classes}, embedding_dim)"
        )
    if radii.shape != (num_classes,):
        raise ValueError(f"radius must have shape ({num_classes},)")
    if not np.isfinite(centroids).all() or not np.isfinite(radii).all():
        raise ValueError("spatial distribution contains non-finite values")
    return centroids, radii


def predict_spatial(
    embeddings: np.ndarray,
    centroids: np.ndarray,
    radii: np.ndarray,
) -> np.ndarray:
    """Apply Holmes' radius-adjusted nearest-centroid classifier."""
    embeddings = np.asarray(embeddings)
    centroids = np.asarray(centroids)
    radii = np.asarray(radii)
    if embeddings.ndim != 2 or centroids.ndim != 2:
        raise ValueError("embeddings and centroids must be two-dimensional")
    if embeddings.shape[1] != centroids.shape[1]:
        raise ValueError("embedding dimensions do not match")
    if radii.shape != (centroids.shape[0],):
        raise ValueError("radius shape does not match centroids")
    adjusted = 1.0 - cosine_similarity(embeddings, centroids)
    adjusted -= radii[None, :]
    return np.argmin(adjusted, axis=1).astype(np.int64, copy=False)


def _index_fingerprint(indices: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(indices, dtype=np.int64)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def _split_contract(
    source_path: Path,
    splits: FlowSplits,
) -> dict[str, Any]:
    return {
        "source_path": str(source_path.resolve()),
        "seed": int(splits.seed),
        "train_count": int(len(splits.train_idx)),
        "valid_count": int(len(splits.model_val_idx)),
        "test_count": int(len(splits.test_idx)),
        "train_fingerprint": _index_fingerprint(splits.train_idx),
        "valid_fingerprint": _index_fingerprint(splits.model_val_idx),
        "test_fingerprint": _index_fingerprint(splits.test_idx),
    }


def prepare_holmes_splits(
    source_path: str | Path,
    splits: FlowSplits,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write Holmes train/valid/test files from the exact MYWF indices."""
    source_path = Path(source_path)
    output_dir = Path(output_dir)
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    contract = _split_contract(source_path, splits)
    names_to_indices = {
        "train": np.asarray(splits.train_idx, dtype=np.int64),
        "valid": np.asarray(splits.model_val_idx, dtype=np.int64),
        "test": np.asarray(splits.test_idx, dtype=np.int64),
    }
    merged = np.concatenate(list(names_to_indices.values()))
    if len(merged) != len(np.unique(merged)):
        raise ValueError("Holmes train/valid/test indices must be disjoint")

    if output_dir.exists():
        contract_path = output_dir / "split_contract.json"
        existing = None
        if contract_path.is_file():
            existing = json.loads(contract_path.read_text(encoding="utf-8"))
        expected_files = {
            name: output_dir / f"{name}.npz" for name in names_to_indices
        }
        if existing == contract and all(path.is_file() for path in expected_files.values()):
            return expected_files
        raise FileExistsError(
            f"{output_dir} exists with a different split contract"
        )

    _enable_holmes_imports()
    from exp.dataset_process.dataset_split import write_split

    with atomic_output_directory(output_dir) as staging:
        for name, indices in names_to_indices.items():
            write_split(
                source_path,
                staging / f"{name}.npz",
                indices,
                progress=True,
            )
        write_json(staging / "split_contract.json", contract)
    return {name: output_dir / f"{name}.npz" for name in names_to_indices}


def evaluate_holmes_checkpoint_model(
    model: torch.nn.Module,
    centroids: np.ndarray,
    radii: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    test_idx: np.ndarray,
    device: str | torch.device = "auto",
    batch_size: int = 128,
) -> dict[int, dict[str, float]]:
    """Evaluate an already-loaded Holmes encoder at all packet checkpoints."""
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")
    indices = np.asarray(test_idx, dtype=np.int64)
    if indices.size == 0:
        raise ValueError("test_idx must not be empty")
    dev = torch.device(
        "cuda"
        if device == "auto" and torch.cuda.is_available()
        else "cpu" if device == "auto" else device
    )
    model = model.to(dev)
    model.eval()
    centroids = np.asarray(centroids)
    radii = np.asarray(radii)

    results: dict[int, dict[str, float]] = {}
    for checkpoint in tqdm(
        PACKET_CHECKPOINTS,
        desc="Evaluating Holmes checkpoints",
        unit="checkpoint",
        dynamic_ncols=True,
    ):
        predictions: list[np.ndarray] = []
        labels: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(indices), batch_size):
                batch_indices = indices[start : start + batch_size]
                taf = np.stack(
                    [
                        build_holmes_prefix_taf(X[int(index)], checkpoint)
                        for index in batch_indices
                    ]
                )
                embeddings = model(torch.from_numpy(taf).to(dev))
                batch_predictions = predict_spatial(
                    embeddings.detach().cpu().numpy(),
                    centroids,
                    radii,
                )
                predictions.append(batch_predictions)
                labels.append(np.asarray(y[batch_indices], dtype=np.int64))
        results[int(checkpoint)] = _classification_metrics(
            np.concatenate(labels),
            np.concatenate(predictions),
        )
    return results


def evaluate_holmes_checkpoints(
    model_path: str | Path,
    spatial_path: str | Path,
    X: np.ndarray,
    y: np.ndarray,
    test_idx: np.ndarray,
    device: str | torch.device = "auto",
    batch_size: int = 128,
) -> dict[int, dict[str, float]]:
    """Load a Holmes encoder and evaluate the official spatial classifier."""
    num_classes = int(np.unique(y).size)
    centroids, radii = load_spatial_distribution(spatial_path, num_classes)
    _enable_holmes_imports()
    from WFlib.models import Holmes

    model = Holmes(num_classes)
    state = torch.load(model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    return evaluate_holmes_checkpoint_model(
        model,
        centroids,
        radii,
        X,
        y,
        test_idx,
        device,
        batch_size,
    )


def save_holmes_checkpoint_results(
    output_dir: str | Path,
    results: dict[int, dict[str, float]],
    metadata: dict[str, Any],
) -> Path:
    """Atomically publish Holmes checkpoint metrics and their contract."""
    output_dir = Path(output_dir)
    expected = tuple(PACKET_CHECKPOINTS)
    if tuple(results) != expected:
        raise ValueError("Holmes results must contain all nine checkpoints in order")
    fields = ("accuracy", "macro_precision", "macro_recall", "macro_f1")
    with atomic_output_directory(output_dir) as staging:
        write_json(
            staging / "checkpoint_metrics.json",
            {
                "metadata": metadata,
                "metrics": {str(key): value for key, value in results.items()},
            },
        )
        with (staging / "checkpoint_metrics.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=("checkpoint_packets", *fields),
            )
            writer.writeheader()
            for checkpoint in expected:
                row = results[checkpoint]
                if any(field not in row for field in fields):
                    raise ValueError("Holmes metrics are incomplete")
                writer.writerow(
                    {
                        "checkpoint_packets": checkpoint,
                        **{field: row[field] for field in fields},
                    }
                )
    return output_dir
