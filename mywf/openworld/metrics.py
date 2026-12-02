"""Shared evaluation for Tempo, Holmes, and conventional open-world classifiers."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from mywf.openworld.data import KNOWN_CLASS_COUNT, UNKNOWN_OUTPUT_LABEL, OpenWorldSplits, combined_indices
from mywf.utils import canonical_json_sha256

def resolve_openworld_evaluation(
    splits: OpenWorldSplits,
    evaluation_role: str,
) -> tuple[np.ndarray, dict[str, object]]:
    if evaluation_role not in {"calibration", "test"}:
        raise ValueError("evaluation_role must be calibration or test")
    indices = combined_indices(splits, evaluation_role)
    fingerprint = canonical_json_sha256(indices.tolist())
    contract: dict[str, object] = {
        "evaluation_role": evaluation_role,
        "evaluation_row_fingerprint": fingerprint,
        "evaluation_samples": int(len(indices)),
    }
    if evaluation_role == "test":
        contract.update(
            {
                "test_row_fingerprint": fingerprint,
                "test_samples": int(len(indices)),
            }
        )
    return indices, contract


def openworld_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    base_ratio: float = 5.0,
) -> dict[str, float]:
    if not np.isfinite(base_ratio) or float(base_ratio) < 0:
        raise ValueError("base_ratio must be a finite non-negative value")
    truth = np.asarray(y_true, dtype=np.int64)
    predictions = np.asarray(y_pred, dtype=np.int64)
    labels = np.concatenate(
        (np.array([UNKNOWN_OUTPUT_LABEL]), np.arange(KNOWN_CLASS_COUNT))
    )
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth,
        predictions,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    known = truth != UNKNOWN_OUTPUT_LABEL
    unknown = ~known
    if not known.any() or not unknown.any():
        raise ValueError("open-world metrics require known and unknown samples")
    known_correct = predictions[known] == truth[known]
    known_rejected = predictions[known] == UNKNOWN_OUTPUT_LABEL
    known_wrong = ~(known_correct | known_rejected)
    known_accuracy = float(np.mean(known_correct))
    known_wrong_rate = float(np.mean(known_wrong))
    unknown_far = float(
        np.mean(predictions[unknown] != UNKNOWN_OUTPUT_LABEL)
    )
    r_denominator = (
        known_accuracy
        + known_wrong_rate
        + float(base_ratio) * unknown_far
    )
    r_precision = (
        known_accuracy / r_denominator if r_denominator > 0 else 0.0
    )
    return {
        "accuracy": float(accuracy_score(truth, predictions)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "known_classification_accuracy": known_accuracy,
        "known_wrong_classification_rate": known_wrong_rate,
        "unknown_recall": float(
            np.mean(predictions[unknown] == UNKNOWN_OUTPUT_LABEL)
        ),
        "unknown_false_accept_rate": unknown_far,
        "known_false_reject_rate": float(
            np.mean(predictions[known] == UNKNOWN_OUTPUT_LABEL)
        ),
        "r_precision": float(r_precision),
    }
