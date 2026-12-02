"""Repeated-partition helpers shared by the two threshold selectors."""
from __future__ import annotations

from collections import Counter
from statistics import NormalDist
from typing import Any, Sequence

import numpy as np

from mywf.train import CollectedOutputs, empirical_bernstein_ucb


Partition = tuple[np.ndarray, np.ndarray]


def candidate_outcome_arrays(
    outputs: CollectedOutputs,
    candidate_thresholds: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute candidate and FlowEnd errors and observation costs."""
    from mywf.threshold_policy import apply_score_threshold_policy

    thresholds = tuple(float(value) for value in candidate_thresholds)
    flow_end = apply_score_threshold_policy(outputs, outputs.stop_scores, None)
    flow_end_errors = (flow_end.predictions != outputs.labels).astype(np.float64)
    flow_end_packets = flow_end.used_packets.astype(np.float64)
    candidate_errors: list[np.ndarray] = []
    candidate_packets: list[np.ndarray] = []
    for threshold in thresholds:
        decision = apply_score_threshold_policy(
            outputs,
            outputs.stop_scores,
            threshold,
        )
        candidate_errors.append(
            (decision.predictions != outputs.labels).astype(np.float64)
        )
        candidate_packets.append(decision.used_packets.astype(np.float64))
    if not candidate_errors:
        raise ValueError("at least one candidate threshold is required")
    return (
        np.stack(candidate_errors),
        np.stack(candidate_packets),
        flow_end_errors,
        flow_end_packets,
    )


def generate_repeated_partitions(
    *,
    sample_count: int,
    calibration_size: int,
    repeats: int,
    seed: int,
) -> tuple[Partition, ...]:
    """Draw deterministic, mutually exclusive calibration/test partitions."""
    if sample_count < 2:
        raise ValueError("sample_count must be at least 2")
    if calibration_size <= 0 or calibration_size >= sample_count:
        raise ValueError("calibration_size must be between 1 and sample_count - 1")
    if repeats <= 0:
        raise ValueError("repeats must be positive")

    rng = np.random.default_rng(int(seed))
    partitions: list[Partition] = []
    for _ in range(int(repeats)):
        order = rng.permutation(int(sample_count)).astype(np.int64, copy=False)
        partitions.append(
            (order[:calibration_size].copy(), order[calibration_size:].copy())
        )
    return tuple(partitions)


def _wilson_interval(successes: int, trials: int, confidence: float) -> tuple[float, float]:
    alpha = 1.0 - float(confidence)
    z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    rate = successes / trials
    denominator = 1.0 + z * z / trials
    center = (rate + z * z / (2.0 * trials)) / denominator
    radius = (
        z
        * np.sqrt(
            rate * (1.0 - rate) / trials
            + z * z / (4.0 * trials * trials)
        )
        / denominator
    )
    return float(max(0.0, center - radius)), float(min(1.0, center + radius))


def audit_risk_partitions(
    *,
    candidate_thresholds: Sequence[float],
    candidate_errors: np.ndarray,
    candidate_packets: np.ndarray,
    flow_end_errors: np.ndarray,
    flow_end_packets: np.ndarray,
    partitions: Sequence[Partition],
    epsilon: float,
    confidence: float,
    selection_method: str = "risk_ucb",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select on each calibration split and audit on its disjoint test split."""
    thresholds = np.asarray(candidate_thresholds, dtype=np.float64)
    errors = np.asarray(candidate_errors, dtype=np.float64)
    packets = np.asarray(candidate_packets, dtype=np.float64)
    base_errors = np.asarray(flow_end_errors, dtype=np.float64)
    base_packets = np.asarray(flow_end_packets, dtype=np.float64)
    if errors.ndim != 2 or packets.shape != errors.shape:
        raise ValueError("candidate errors and packets must share shape [K, N]")
    if len(thresholds) != errors.shape[0]:
        raise ValueError("one threshold is required for each candidate row")
    if base_errors.shape != (errors.shape[1],) or base_packets.shape != (
        errors.shape[1],
    ):
        raise ValueError("FlowEnd arrays must have one value per sample")
    if not partitions:
        raise ValueError("at least one partition is required")
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be in [0, 1]")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if selection_method not in ("risk_ucb", "empirical_mean"):
        raise ValueError("selection_method must be risk_ucb or empirical_mean")

    deltas = errors - base_errors[None, :]
    candidate_count = len(thresholds) + 1
    rows: list[dict[str, Any]] = []
    for repeat_index, (calibration_raw, test_raw) in enumerate(partitions):
        calibration = np.asarray(calibration_raw, dtype=np.int64)
        test = np.asarray(test_raw, dtype=np.int64)
        if len(calibration) < 2 or len(test) == 0:
            raise ValueError("each partition needs at least two calibration samples and one test sample")
        if len(np.intersect1d(calibration, test)) != 0:
            raise ValueError("calibration and test indices must be disjoint")

        eligible: list[tuple[float, float, float, int, float]] = []
        for candidate_index, threshold in enumerate(thresholds):
            calibration_delta = deltas[candidate_index, calibration]
            ucb = empirical_bernstein_ucb(
                calibration_delta,
                candidate_count,
                1.0 - confidence,
            )
            criterion = ucb if selection_method == "risk_ucb" else float(calibration_delta.mean())
            if criterion <= epsilon:
                mean_packets = float(packets[candidate_index, calibration].mean())
                accuracy = float(1.0 - errors[candidate_index, calibration].mean())
                eligible.append(
                    (mean_packets, -accuracy, -float(threshold), candidate_index, ucb)
                )

        if eligible:
            _, _, _, selected_index, calibration_ucb = min(eligible)
            selected_threshold: float | None = float(thresholds[selected_index])
            test_delta = float(deltas[selected_index, test].mean())
            test_accuracy = float(1.0 - errors[selected_index, test].mean())
            test_packets = float(packets[selected_index, test].mean())
            fallback = False
        else:
            selected_index = -1
            selected_threshold = None
            calibration_ucb = 0.0
            test_delta = 0.0
            test_accuracy = float(1.0 - base_errors[test].mean())
            test_packets = float(base_packets[test].mean())
            fallback = True

        rows.append(
            {
                "repeat_index": int(repeat_index),
                "selection_method": selection_method,
                "selected_candidate_index": int(selected_index),
                "selected_threshold": selected_threshold,
                "calibration_ucb": float(calibration_ucb),
                "calibration_empirical_delta": (
                    0.0 if fallback else float(deltas[selected_index, calibration].mean())
                ),
                "test_paired_delta": test_delta,
                "test_accuracy": test_accuracy,
                "test_mean_observed_packets": test_packets,
                "violation": bool(test_delta > epsilon),
                "flow_end_fallback": fallback,
                "calibration_samples": int(len(calibration)),
                "test_samples": int(len(test)),
            }
        )

    violation_count = sum(bool(row["violation"]) for row in rows)
    lower, upper = _wilson_interval(violation_count, len(rows), 0.95)
    test_deltas = np.asarray(
        [row["test_paired_delta"] for row in rows], dtype=np.float64
    )
    test_accuracies = np.asarray(
        [row["test_accuracy"] for row in rows], dtype=np.float64
    )
    test_packets = np.asarray(
        [row["test_mean_observed_packets"] for row in rows], dtype=np.float64
    )
    fallback_count = sum(bool(row["flow_end_fallback"]) for row in rows)
    summary = {
        "selection_method": selection_method,
        "repeats": int(len(rows)),
        "violation_count": int(violation_count),
        "violation_frequency": float(violation_count / len(rows)),
        "violation_frequency_wilson95_lower": lower,
        "violation_frequency_wilson95_upper": upper,
        "mean_test_paired_delta": float(test_deltas.mean()),
        "p95_test_paired_delta": float(np.quantile(test_deltas, 0.95)),
        "max_test_paired_delta": float(test_deltas.max()),
        "mean_test_accuracy": float(test_accuracies.mean()),
        "mean_test_observed_packets": float(test_packets.mean()),
        "flow_end_fallback_count": int(fallback_count),
        "flow_end_fallback_frequency": float(fallback_count / len(rows)),
        "epsilon": float(epsilon),
        "confidence": float(confidence),
        "candidate_count_including_fallback": int(candidate_count),
    }
    return rows, summary
