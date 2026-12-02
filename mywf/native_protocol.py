"""NumPy-only shared split and metric semantics for native WF baselines.

Source labels are 0..C-1 for monitored websites and C for unmonitored visits.
Legacy known_/unknown_ split keys remain readable without renaming user files.
"""
from __future__ import annotations

import numpy as np


ROLES = ("train", "model_val", "calibration", "test")


def _indices(values, row_count, name):
    result = np.asarray(values)
    if (result.ndim != 1 or not len(result) or result.dtype.kind not in "iu"
            or np.any(result < 0) or np.any(result >= row_count)):
        raise ValueError(f"{name} must be nonempty in-range integer flow IDs")
    return result.astype(np.int64, copy=False)


def canonical_splits(split_mapping, labels, *, scenario="closed-world", monitored_classes=95):
    """Read saved four-role or eight-group OW partitions without resplitting."""
    truth = np.asarray(labels)
    if truth.ndim != 1 or not len(truth) or truth.dtype.kind not in "iu":
        raise ValueError("source labels must be a nonempty integer vector")
    if scenario not in ("closed-world", "open-world"):
        raise ValueError("scenario must be closed-world or open-world")
    classes = np.unique(truth)
    if not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError("source labels must be consecutive from zero")
    if scenario == "open-world" and not np.array_equal(classes, np.arange(monitored_classes + 1)):
        raise ValueError("open-world source must contain C monitored classes and unmonitored label C")

    legacy_keys = [f"{group}_{role}_idx" for group in ("known", "unknown") for role in ROLES]
    has_legacy = any(key in split_mapping for key in legacy_keys)
    if has_legacy and scenario != "open-world":
        raise ValueError("eight-group partitions require the open-world scenario")
    parts = {}
    if has_legacy:
        if not all(key in split_mapping for key in legacy_keys):
            raise ValueError("all eight saved open-world groups are required")
        for role in ROLES:
            monitored = _indices(split_mapping[f"known_{role}_idx"], len(truth), f"monitored {role}")
            unmonitored = _indices(split_mapping[f"unknown_{role}_idx"], len(truth), f"unmonitored {role}")
            if np.any(truth[monitored] >= monitored_classes) or np.any(truth[unmonitored] != monitored_classes):
                raise ValueError(f"monitored/unmonitored labels do not match saved {role} groups")
            parts[role] = np.sort(np.concatenate((monitored, unmonitored)))
    else:
        for role in ROLES:
            key = role + "_idx"
            if key not in split_mapping:
                raise ValueError(f"missing shared split {key}")
            parts[role] = _indices(split_mapping[key], len(truth), key)
    combined = np.concatenate(list(parts.values()))
    if not np.array_equal(np.sort(combined), np.arange(len(truth))):
        raise ValueError("shared roles must be disjoint and cover every source flow exactly once")
    for role, indices in parts.items():
        if not np.array_equal(np.unique(truth[indices]), classes):
            raise ValueError(f"shared {role} role must contain every class")
    return parts


def openworld_decision_metrics(
    labels, predictions, packets, *, terminal=None, num_monitored=95, base_ratio=5.0,
):
    """Metrics on frozen first decisions; endpoint rejection is not early rejection."""
    truth, output = np.asarray(labels), np.asarray(predictions)
    cost = np.asarray(packets, dtype=np.float64)
    if (truth.ndim != 1 or not len(truth) or output.shape != truth.shape or cost.shape != truth.shape
            or truth.dtype.kind not in "iu" or output.dtype.kind not in "iu"):
        raise ValueError("labels, predictions and packet counts must be aligned one-dimensional vectors")
    if (num_monitored < 1 or int(num_monitored) != num_monitored
            or np.any(truth < 0) or np.any(truth > num_monitored)
            or np.any(output < 0) or np.any(output > num_monitored)):
        raise ValueError("open-world labels and predictions must use 0..C, with C meaning unmonitored")
    if not np.isfinite(cost).all() or np.any(cost <= 0):
        raise ValueError("first-decision observation costs must be positive and finite")
    if not np.isfinite(base_ratio) or base_ratio < 0:
        raise ValueError("base_ratio must be finite and nonnegative")
    monitored = truth < num_monitored
    unmonitored = ~monitored
    if not monitored.any() or not unmonitored.any():
        raise ValueError("open-world metrics require both monitored and unmonitored flows")
    class_count = int(num_monitored) + 1
    true_positive = np.bincount(truth[truth == output], minlength=class_count)
    predicted_count = np.bincount(output, minlength=class_count)
    true_count = np.bincount(truth, minlength=class_count)
    precision = np.divide(true_positive, predicted_count,
                          out=np.zeros(class_count), where=predicted_count > 0)
    recall = np.divide(true_positive, true_count,
                       out=np.zeros(class_count), where=true_count > 0)
    f1 = np.divide(2 * true_positive, predicted_count + true_count,
                   out=np.zeros(class_count), where=predicted_count + true_count > 0)
    monitored_correct = float(np.mean(output[monitored] == truth[monitored]))
    monitored_rejected = output[monitored] == num_monitored
    monitored_wrong = float(np.mean((output[monitored] != truth[monitored]) & ~monitored_rejected))
    far = float(np.mean(output[unmonitored] != num_monitored))
    denominator = monitored_correct + monitored_wrong + float(base_ratio) * far
    early_rejection = None
    if terminal is not None:
        ended = np.asarray(terminal)
        if ended.shape != truth.shape or ended.dtype.kind != "b":
            raise ValueError("terminal must be an aligned boolean vector")
        early_rejection = float(np.mean((output[unmonitored] == num_monitored) & ~ended[unmonitored]))
    return {
        "accuracy": float(np.mean(truth == output)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "mean_packets": float(cost.mean()),
        "p90_packets": float(np.quantile(cost, 0.9)),
        "monitored_false_reject_rate": float(monitored_rejected.mean()),
        "unmonitored_false_accept_rate": far,
        "monitored_classification_accuracy": monitored_correct,
        "monitored_wrong_classification_rate": monitored_wrong,
        "unmonitored_recall": float(np.mean(output[unmonitored] == num_monitored)),
        "monitored_mean_packets": float(cost[monitored].mean()),
        "unmonitored_mean_packets": float(cost[unmonitored].mean()),
        "early_unmonitored_rejection_rate": early_rejection,
        "r_precision": monitored_correct / denominator if denominator > 0 else 0.0,
        "base_ratio": float(base_ratio),
        "monitored_count": int(monitored.sum()),
        "unmonitored_count": int(unmonitored.sum()),
    }
