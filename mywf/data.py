"""CW.npz reading, signed-trace decoding, stratified splits, normalization."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm

from mywf.utils import DEFAULT_SEED, atomic_file, canonical_json_sha256
from mywf.unified_data import decode_trace, fixed_split_arrays, memmap_member

# ---------------------------------------------------------------------------
# Raw NPZ access
# ---------------------------------------------------------------------------

PACKET_CHECKPOINTS = (50, 100, 200, 400, 800, 1600, 3200, 6400, 10000)
CHECKPOINT_COUNT = len(PACKET_CHECKPOINTS)
COST_NORMALIZER = 10000


def load_cw_data(source_path: str | Path):
    """Return (X, y) from CW.npz as numpy arrays."""
    source_path = Path(source_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Source data not found: {source_path}")
    if source_path.with_suffix('.manifest.json').is_file():
        X, y = memmap_member(source_path, 'X'), memmap_member(source_path, 'y')
    else:
        with np.load(source_path, allow_pickle=False) as data:
            X, y = np.asarray(data["X"]), np.asarray(data["y"])
    if not (X.ndim == 2 or (X.ndim == 3 and X.shape[-1] == 2)) or y.ndim != 1 or X.shape[0] != len(y):
        raise ValueError(f"CW.npz shape mismatch: X {X.shape}, y {y.shape}")
    expected_labels = np.arange(len(np.unique(y)), dtype=np.int64)
    if not np.array_equal(np.unique(y), expected_labels):
        raise ValueError("Labels must be continuous 0..K-1")
    return X, y.astype(np.int64, copy=False)


def decode_signed_trace(row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert a signed trace row into (timestamps, directions).
    
    Absolute value = timestamp, sign = direction (+1 out, -1 in).
    Trailing zeros mark padding and are removed.
    """
    return decode_trace(row)


# ---------------------------------------------------------------------------
# Stratified splits (complete-flow level)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FlowSplits:
    train_idx: np.ndarray
    model_val_idx: np.ndarray
    calibration_idx: np.ndarray
    test_idx: np.ndarray
    seed: int

    def fingerprint(self) -> str:
        return canonical_json_sha256({
            "seed": int(self.seed),
            "train_idx": self.train_idx.tolist(),
            "model_val_idx": self.model_val_idx.tolist(),
            "calibration_idx": self.calibration_idx.tolist(),
            "test_idx": self.test_idx.tolist(),
        })


def make_stratified_splits(
    labels: np.ndarray, seed: int = DEFAULT_SEED
) -> FlowSplits:
    """80/5/5/10 stratified split by complete flows."""
    all_idx = np.arange(len(labels), dtype=np.int64)

    def _split(indices, labels_sub, test_size, rng_seed):
        s = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=rng_seed)
        left, right = next(s.split(indices, labels_sub))
        return indices[left], indices[right]

    train_idx, holdout = _split(all_idx, labels, 0.2, seed)
    val_idx, test_idx = _split(holdout, labels[holdout], 0.5, seed)
    model_val_idx, calibration_idx = _split(
        val_idx, labels[val_idx], 0.5, seed
    )

    splits = FlowSplits(
        train_idx=np.sort(train_idx),
        model_val_idx=np.sort(model_val_idx),
        calibration_idx=np.sort(calibration_idx),
        test_idx=np.sort(test_idx),
        seed=seed,
    )
    _validate_splits(splits, labels)
    return splits


def _validate_splits(splits: FlowSplits, labels: np.ndarray) -> None:
    all_parts = [splits.train_idx, splits.model_val_idx, splits.calibration_idx, splits.test_idx]
    merged = np.concatenate(all_parts)
    assert len(merged) == len(labels) and len(np.unique(merged)) == len(labels), \
        "Splits must be disjoint and cover all samples"
    expected = np.unique(labels)
    for name, idx in [("train", splits.train_idx), ("model_val", splits.model_val_idx),
                       ("calibration", splits.calibration_idx), ("test", splits.test_idx)]:
        assert np.array_equal(np.unique(labels[idx]), expected), \
            f"{name} split missing classes"


def save_splits(path: str | Path, splits: FlowSplits) -> None:
    with atomic_file(path) as staging:
        with staging.open("wb") as f:
            np.savez(f,
                     train_idx=splits.train_idx,
                     model_val_idx=splits.model_val_idx,
                     calibration_idx=splits.calibration_idx,
                     test_idx=splits.test_idx,
                     seed=np.asarray(splits.seed, dtype=np.int64))


def load_splits(path: str | Path, labels: np.ndarray) -> FlowSplits:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as a:
        splits = FlowSplits(
            train_idx=np.asarray(a["train_idx"], dtype=np.int64),
            model_val_idx=np.asarray(a["model_val_idx"], dtype=np.int64),
            calibration_idx=np.asarray(a["calibration_idx"], dtype=np.int64),
            test_idx=np.asarray(a["test_idx"], dtype=np.int64),
            seed=int(np.asarray(a["seed"]).item()),
        )
    _validate_splits(splits, labels)
    return splits


def splits_for_source(source: str | Path, labels: np.ndarray, seed: int = DEFAULT_SEED) -> FlowSplits:
    """Fixed author partitions take precedence over the model's random seed."""
    fixed = fixed_split_arrays(source, labels)
    if fixed is None:
        return make_stratified_splits(labels, seed)
    return load_splits(Path(source).with_suffix('.splits.npz'), labels)


# ---------------------------------------------------------------------------
# Normalization statistics (train-only)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NormalizationStats:
    # Historical normalization.npz key names, also used for WTCM checkpoints.
    taf_mean: np.ndarray   # shape: (channels,)
    taf_std: np.ndarray    # shape: (channels,)
    aux_mean: np.ndarray   # (3,)
    aux_std: np.ndarray    # (3,)
    split_fingerprint: str

    def digest(self) -> str:
        return canonical_json_sha256({
            "taf_mean": self.taf_mean.tolist(),
            "taf_std": self.taf_std.tolist(),
            "aux_mean": self.aux_mean.tolist(),
            "aux_std": self.aux_std.tolist(),
            "split_fingerprint": self.split_fingerprint,
        })

    def save(self, path: str | Path) -> None:
        with atomic_file(path) as staging:
            with staging.open("wb") as f:
                np.savez(f,
                         taf_mean=self.taf_mean.astype(np.float64),
                         taf_std=self.taf_std.astype(np.float64),
                         aux_mean=self.aux_mean.astype(np.float64),
                         aux_std=self.aux_std.astype(np.float64),
                         split_fingerprint=np.asarray(self.split_fingerprint))

    @classmethod
    def load(cls, path: str | Path) -> "NormalizationStats":
        with np.load(path, allow_pickle=False) as a:
            return cls(
                taf_mean=np.asarray(a["taf_mean"], dtype=np.float64),
                taf_std=np.asarray(a["taf_std"], dtype=np.float64),
                aux_mean=np.asarray(a["aux_mean"], dtype=np.float64),
                aux_std=np.asarray(a["aux_std"], dtype=np.float64),
                split_fingerprint=str(np.asarray(a["split_fingerprint"]).item()),
            )


def compute_normalization(
    X: np.ndarray,
    train_indices: np.ndarray,
    split_fingerprint: str,
) -> NormalizationStats:
    """Compute selected representation statistics over train set only."""
    from mywf.features import build_flow_features, feature_spec

    channels = feature_spec(X)['input_channels']
    wtcm_sum = np.zeros(channels, dtype=np.float64)
    wtcm_sq = np.zeros(channels, dtype=np.float64)
    aux_sum = np.zeros(3, dtype=np.float64)
    aux_sq = np.zeros(3, dtype=np.float64)
    wtcm_count = 0
    aux_count = 0

    for idx in tqdm(train_indices, desc="Computing normalization", unit="flow", dynamic_ncols=True):
        row = X[int(idx)]
        feat = build_flow_features(row)
        mask = feat.valid_mask
        wtcm = feat.matrix.astype(np.float64)
        aux = feat.auxiliary.astype(np.float64)
        masked_wtcm = wtcm * mask[:, None, None]
        masked_aux = aux * mask[:, None]
        wtcm_sum += masked_wtcm.sum(axis=(0, 2))
        wtcm_sq += (masked_wtcm ** 2).sum(axis=(0, 2))
        aux_sum += masked_aux.sum(axis=0)
        aux_sq += (masked_aux ** 2).sum(axis=0)
        valid_count = int(mask.sum())
        wtcm_count += valid_count * wtcm.shape[-1]
        aux_count += valid_count

    taf_mean = wtcm_sum / wtcm_count
    aux_mean = aux_sum / aux_count
    taf_std = np.sqrt(np.maximum(wtcm_sq / wtcm_count - taf_mean ** 2, 0.0))
    aux_std = np.sqrt(np.maximum(aux_sq / aux_count - aux_mean ** 2, 0.0))
    taf_std[taf_std < 1e-8] = 1.0
    aux_std[aux_std < 1e-8] = 1.0

    return NormalizationStats(
        taf_mean=taf_mean, taf_std=taf_std,
        aux_mean=aux_mean, aux_std=aux_std,
        split_fingerprint=split_fingerprint,
    )
