"""OW data loading, shared complete-flow splits, and label mapping."""
from __future__ import annotations

from dataclasses import dataclass, fields
import os
from pathlib import Path
import struct
import zipfile

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from mywf.utils import (
    DEFAULT_SEED,
    atomic_file,
    canonical_json_sha256,
    sha256_file,
)


KNOWN_CLASS_COUNT = 95
UNKNOWN_SOURCE_LABEL = 95
UNKNOWN_OUTPUT_LABEL = -1
ROLE_NAMES = ("train", "model_val", "calibration", "test")
_ZIP_LOCAL_HEADER = struct.Struct("<4s5H3L2H")


def _read_npy_header(stream) -> tuple[tuple[int, ...], bool, np.dtype]:
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(
            stream
        )
    elif version in ((2, 0), (3, 0)):
        shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(
            stream
        )
    else:
        raise ValueError(f"unsupported NPY version {version}")
    return tuple(shape), bool(fortran_order), np.dtype(dtype)


def _memory_map_stored_npz_member(
    path: Path, key: str
) -> np.memmap:
    member_name = f"{key}.npy"
    with zipfile.ZipFile(path, "r") as archive:
        try:
            info = archive.getinfo(member_name)
        except KeyError as error:
            raise ValueError(f"OW.npz must contain {key}") from error
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError(
                f"OW.npz member {member_name} must be stored without ZIP "
                "compression for bounded-memory access"
            )
    with path.open("rb") as source:
        source.seek(info.header_offset)
        header = source.read(_ZIP_LOCAL_HEADER.size)
        if len(header) != _ZIP_LOCAL_HEADER.size:
            raise ValueError(f"incomplete ZIP header for {member_name}")
        fields_in_header = _ZIP_LOCAL_HEADER.unpack(header)
        if fields_in_header[0] != b"PK\x03\x04":
            raise ValueError(f"invalid ZIP header for {member_name}")
        source.seek(fields_in_header[9] + fields_in_header[10], 1)
        shape, fortran_order, dtype = _read_npy_header(source)
        offset = source.tell()
    return np.memmap(
        path,
        mode="r",
        dtype=dtype,
        offset=offset,
        shape=shape,
        order="F" if fortran_order else "C",
    )


def load_ow_data(source_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    path = Path(source_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    X = _memory_map_stored_npz_member(path, "X")
    y = np.asarray(
        _memory_map_stored_npz_member(path, "y"), dtype=np.int64
    )
    if not (X.ndim == 2 or (X.ndim == 3 and X.shape[-1] == 2)) or y.ndim != 1 or len(X) != len(y):
        raise ValueError(f"OW.npz shape mismatch: X {X.shape}, y {y.shape}")
    expected = np.arange(KNOWN_CLASS_COUNT + 1, dtype=np.int64)
    if not np.array_equal(np.unique(y), expected):
        raise ValueError("OW labels must cover exactly 0..95")
    return X, y


def verify_source_sha256(
    source_path: str | Path, expected_sha256: str
) -> str:
    """Verify that an evaluation source is the exact frozen training file."""
    source = Path(source_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        raise ValueError("expected source SHA-256 must be a 64-character digest")
    actual = sha256_file(source)
    if actual.lower() != expected_sha256.lower():
        raise ValueError("source SHA-256 does not match the frozen contract")
    return actual


def effective_ow_num_workers(
    requested: int, platform_name: str | None = None
) -> int:
    """Avoid copying multi-gigabyte OW feature caches via Windows spawn."""
    workers = int(requested)
    if workers < 0:
        raise ValueError("num_workers must be non-negative")
    return 0 if (platform_name or os.name) == "nt" else workers


@dataclass(frozen=True)
class OpenWorldSplits:
    known_train_idx: np.ndarray
    known_model_val_idx: np.ndarray
    known_calibration_idx: np.ndarray
    known_test_idx: np.ndarray
    unknown_train_idx: np.ndarray
    unknown_model_val_idx: np.ndarray
    unknown_calibration_idx: np.ndarray
    unknown_test_idx: np.ndarray
    seed: int

    def all_index_arrays(self) -> tuple[np.ndarray, ...]:
        return tuple(
            getattr(self, field.name)
            for field in fields(self)
            if field.name.endswith("_idx")
        )

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            field.name: getattr(self, field.name).tolist()
            for field in fields(self)
            if field.name.endswith("_idx")
        }
        payload["seed"] = int(self.seed)
        return payload

    def fingerprint(self) -> str:
        return canonical_json_sha256(self.to_payload())


def _split_stratified(
    indices: np.ndarray,
    labels: np.ndarray,
    test_size: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=seed,
    )
    left, right = next(splitter.split(indices, labels))
    return indices[left], indices[right]


def make_openworld_splits(
    labels: np.ndarray,
    seed: int = DEFAULT_SEED,
) -> OpenWorldSplits:
    y = np.asarray(labels, dtype=np.int64)
    if y.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    if not np.array_equal(
        np.unique(y), np.arange(KNOWN_CLASS_COUNT + 1, dtype=np.int64)
    ):
        raise ValueError("OW labels must cover exactly 0..95")

    all_indices = np.arange(len(y), dtype=np.int64)
    known = all_indices[y < UNKNOWN_SOURCE_LABEL]
    unknown = all_indices[y == UNKNOWN_SOURCE_LABEL]

    known_train, known_holdout = _split_stratified(
        known, y[known], 0.20, seed
    )
    known_val_cal, known_test = _split_stratified(
        known_holdout, y[known_holdout], 0.50, seed
    )
    known_model_val, known_calibration = _split_stratified(
        known_val_cal, y[known_val_cal], 0.50, seed
    )

    permutation = np.random.default_rng(seed).permutation(unknown)
    unknown_count = len(permutation)
    train_count = int(np.floor(0.80 * unknown_count))
    model_val_count = int(np.floor(0.05 * unknown_count))
    calibration_count = int(np.floor(0.05 * unknown_count))
    model_val_end = train_count + model_val_count
    calibration_end = model_val_end + calibration_count

    splits = OpenWorldSplits(
        known_train_idx=np.sort(known_train),
        known_model_val_idx=np.sort(known_model_val),
        known_calibration_idx=np.sort(known_calibration),
        known_test_idx=np.sort(known_test),
        unknown_train_idx=np.sort(permutation[:train_count]),
        unknown_model_val_idx=np.sort(permutation[train_count:model_val_end]),
        unknown_calibration_idx=np.sort(
            permutation[model_val_end:calibration_end]
        ),
        unknown_test_idx=np.sort(permutation[calibration_end:]),
        seed=int(seed),
    )
    _validate_openworld_splits(splits, y)
    return splits


def _validate_openworld_splits(
    splits: OpenWorldSplits,
    labels: np.ndarray,
) -> None:
    y = np.asarray(labels, dtype=np.int64)
    arrays = splits.all_index_arrays()
    if any(array.ndim != 1 or len(array) == 0 for array in arrays):
        raise ValueError("every split role must be non-empty")
    merged = np.concatenate(arrays)
    if len(merged) != len(y) or len(np.unique(merged)) != len(y):
        raise ValueError("split indices must cover every row exactly once")
    if merged.min() < 0 or merged.max() >= len(y):
        raise ValueError("split index is out of range")

    expected_known = np.arange(KNOWN_CLASS_COUNT, dtype=np.int64)
    for role in ROLE_NAMES:
        known = getattr(splits, f"known_{role}_idx")
        unknown = getattr(splits, f"unknown_{role}_idx")
        if not np.array_equal(np.unique(y[known]), expected_known):
            raise ValueError(f"known_{role} role must contain all 95 classes")
        if np.any(y[unknown] != UNKNOWN_SOURCE_LABEL):
            raise ValueError(f"unknown_{role} role contains known rows")


def combined_indices(splits: OpenWorldSplits, role: str) -> np.ndarray:
    if role not in ROLE_NAMES:
        raise ValueError(f"unknown split role: {role}")
    return np.sort(
        np.concatenate(
            (
                getattr(splits, f"known_{role}_idx"),
                getattr(splits, f"unknown_{role}_idx"),
            )
        )
    )


def map_unknown_label(values: np.ndarray) -> np.ndarray:
    mapped = np.asarray(values, dtype=np.int64).copy()
    mapped[mapped == UNKNOWN_SOURCE_LABEL] = UNKNOWN_OUTPUT_LABEL
    return mapped


def save_openworld_splits(
    path: str | Path,
    splits: OpenWorldSplits,
) -> None:
    with atomic_file(path) as staging:
        with staging.open("wb") as handle:
            np.savez(
                handle,
                **{
                    field.name: getattr(splits, field.name)
                    for field in fields(splits)
                    if field.name.endswith("_idx")
                },
                seed=np.asarray(splits.seed, dtype=np.int64),
            )


def load_openworld_splits(
    path: str | Path,
    labels: np.ndarray,
) -> OpenWorldSplits:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    with np.load(source, allow_pickle=False) as data:
        splits = OpenWorldSplits(
            known_train_idx=np.asarray(data["known_train_idx"], dtype=np.int64),
            known_model_val_idx=np.asarray(
                data["known_model_val_idx"], dtype=np.int64
            ),
            known_calibration_idx=np.asarray(
                data["known_calibration_idx"], dtype=np.int64
            ),
            known_test_idx=np.asarray(data["known_test_idx"], dtype=np.int64),
            unknown_train_idx=np.asarray(
                data["unknown_train_idx"], dtype=np.int64
            ),
            unknown_model_val_idx=np.asarray(
                data["unknown_model_val_idx"], dtype=np.int64
            ),
            unknown_calibration_idx=np.asarray(
                data["unknown_calibration_idx"], dtype=np.int64
            ),
            unknown_test_idx=np.asarray(
                data["unknown_test_idx"], dtype=np.int64
            ),
            seed=int(np.asarray(data["seed"]).item()),
        )
    _validate_openworld_splits(splits, labels)
    return splits


def openworld_splits_for_source(source: str | Path, labels: np.ndarray, seed: int = DEFAULT_SEED) -> OpenWorldSplits:
    from mywf.unified_data import fixed_split_arrays
    if fixed_split_arrays(source, labels) is None:
        return make_openworld_splits(labels, seed)
    return load_openworld_splits(Path(source).with_suffix('.splits.npz'), labels)
