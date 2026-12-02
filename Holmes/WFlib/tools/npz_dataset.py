import contextlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .feature_io import align_row
from .npz_io import (
    open_npz_memmap,
    read_member_metadata,
)


def transform_sample(row, feature_type, seq_len):
    """Apply the legacy feature transform to one source sample."""
    if feature_type == "DIR":
        transformed = align_row(np.sign(row), seq_len)[np.newaxis]
    elif feature_type == "DT":
        transformed = align_row(row, seq_len)[np.newaxis]
    elif feature_type == "DT2":
        direction = align_row(np.sign(row), seq_len)
        timing = np.diff(np.abs(row), axis=-1)
        timing[timing < 0] = 0
        timing = align_row(timing, seq_len)
        transformed = np.stack((direction, timing), axis=0)
    elif feature_type == "TAM":
        transformed = align_row(row, seq_len)[np.newaxis]
    elif feature_type in {"TAF", "MTAF"}:
        transformed = align_row(row, seq_len)
    elif feature_type == "Origin":
        return np.array(align_row(row, seq_len), copy=True)
    else:
        raise ValueError(f"Feature type {feature_type} is not matched.")

    owned = np.asarray(transformed, dtype=np.float32).copy()
    return torch.from_numpy(owned)


def select_class_samples(
    dataset,
    num_classes,
    samples_per_class,
    minimum_per_class=None,
):
    """Materialize only the first source-order samples needed per class."""
    if samples_per_class <= 0:
        raise ValueError("samples_per_class must be greater than zero")
    minimum = (
        samples_per_class
        if minimum_per_class is None
        else minimum_per_class
    )
    if minimum <= 0 or minimum > samples_per_class:
        raise ValueError(
            "minimum_per_class must be in "
            "[1, samples_per_class]"
        )
    selected = [[] for _ in range(num_classes)]
    remaining = num_classes * samples_per_class
    for index, raw_label in enumerate(dataset.labels):
        label = int(raw_label)
        if not 0 <= label < num_classes:
            raise ValueError(
                f"Label {label} is outside [0, {num_classes})"
            )
        if len(selected[label]) < samples_per_class:
            selected[label].append(index)
            remaining -= 1
            if remaining == 0:
                break

    missing = [
        class_index
        for class_index, indices in enumerate(selected)
        if len(indices) < minimum
    ]
    if missing:
        raise ValueError(
            "Not enough samples for classes "
            + ", ".join(str(value) for value in missing)
        )

    features = []
    labels = []
    for indices in selected:
        for index in indices:
            feature, label = dataset[index]
            if not isinstance(feature, torch.Tensor):
                feature = torch.as_tensor(feature)
            features.append(feature)
            labels.append(label)
    return torch.stack(features), torch.stack(labels)


class NpzDataset(Dataset):
    """PyTorch Dataset that maps NPZ members independently in each worker."""

    def __init__(self, path, feature_type, seq_len, num_tabs=1):
        self.path = str(Path(path))
        self.feature_type = feature_type
        self.seq_len = seq_len
        self.num_tabs = num_tabs
        self._x_metadata = read_member_metadata(self.path, "X")
        self._y_metadata = read_member_metadata(self.path, "y")
        if not self._x_metadata.shape or not self._y_metadata.shape:
            raise ValueError("X and y must contain a sample dimension")
        if self._x_metadata.shape[0] != self._y_metadata.shape[0]:
            raise ValueError("X and y must have the same sample count")
        self._stack = None
        self._X = None
        self._y = None
        self._labels_cache = None

    @property
    def x_shape(self):
        return self._x_metadata.shape

    @property
    def y_shape(self):
        return self._y_metadata.shape

    def _ensure_open(self):
        if self._X is not None:
            return
        stack = contextlib.ExitStack()
        try:
            X = stack.enter_context(open_npz_memmap(self.path, "X"))
            y = stack.enter_context(open_npz_memmap(self.path, "y"))
        except Exception:
            stack.close()
            raise
        self._stack = stack
        self._X = X
        self._y = y

    @property
    def labels(self):
        if self._labels_cache is None:
            if self._y is not None:
                self._labels_cache = np.array(self._y, copy=True)
            else:
                with open_npz_memmap(self.path, "y") as y:
                    self._labels_cache = np.array(y, copy=True)
        return self._labels_cache

    @property
    def num_classes(self):
        labels = self.labels
        if self.num_tabs == 1:
            unique_labels = np.unique(labels)
            if unique_labels.size == 0:
                raise ValueError("Dataset labels must not be empty")
            if not np.array_equal(
                unique_labels,
                np.arange(unique_labels.size),
            ):
                raise AssertionError("Labels are not continuous")
            return unique_labels.size
        if labels.ndim < 2:
            raise ValueError("Multi-tab labels must have a class dimension")
        return labels.shape[1]

    def __len__(self):
        return self._x_metadata.shape[0]

    def __getitem__(self, index):
        self._ensure_open()
        feature = transform_sample(
            self._X[index],
            self.feature_type,
            self.seq_len,
        )
        if self.num_tabs == 1:
            label = torch.tensor(self._y[index], dtype=torch.int64)
        else:
            label = torch.tensor(self._y[index], dtype=torch.float32)
        return feature, label

    def close(self):
        stack = self._stack
        self._stack = None
        self._X = None
        self._y = None
        if stack is not None:
            stack.close()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_stack"] = None
        state["_X"] = None
        state["_y"] = None
        return state

    def __del__(self):
        self.close()
