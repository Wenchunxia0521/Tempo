"""Apply a frozen stopping threshold to offline prefix predictions."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from mywf.train import CollectedOutputs


@dataclass(frozen=True)
class PolicyDecision:
    predictions: np.ndarray
    stop_indices: np.ndarray
    used_packets: np.ndarray


def _last_valid_indices(outputs: CollectedOutputs) -> np.ndarray:
    counts = outputs.valid_mask.sum(axis=1)
    if np.any(counts <= 0):
        raise ValueError("every flow must contain at least one valid step")
    return counts.astype(np.int64) - 1


def _decision_at_indices(
    outputs: CollectedOutputs, stop_indices: np.ndarray
) -> PolicyDecision:
    rows = np.arange(len(outputs.labels))
    indices = np.asarray(stop_indices, dtype=np.int64)
    predictions = outputs.logits[rows, indices].argmax(axis=1).astype(np.int64)
    packets = outputs.observed_packets[rows, indices].astype(np.int64, copy=True)
    return PolicyDecision(predictions, indices, packets)


def apply_score_threshold_policy(
    outputs: CollectedOutputs,
    scores: np.ndarray,
    threshold: float | None,
) -> PolicyDecision:
    """Freeze the first non-FlowEnd score crossing, with FlowEnd fallback."""
    score_array = np.asarray(scores, dtype=np.float64)
    if score_array.shape != outputs.valid_mask.shape:
        raise ValueError(
            f"scores shape {score_array.shape} != {outputs.valid_mask.shape}"
        )
    last_indices = _last_valid_indices(outputs)
    stop_indices = last_indices.copy()
    if threshold is not None:
        value = float(threshold)
        if not math.isfinite(value):
            raise ValueError("threshold must be finite or None")
        non_final = outputs.valid_mask.copy()
        non_final[np.arange(len(last_indices)), last_indices] = False
        crossings = (score_array >= value) & non_final
        has_crossing = crossings.any(axis=1)
        stop_indices[has_crossing] = crossings.argmax(axis=1)[has_crossing]
    return _decision_at_indices(outputs, stop_indices)
