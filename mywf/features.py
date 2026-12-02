"""Tempo WTCM feature structures and direction-only inputs for the baselines."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class FlowFeatures:
    matrix: np.ndarray
    auxiliary: np.ndarray
    valid_mask: np.ndarray
    observed_packets: np.ndarray
    flow_end: np.ndarray


@dataclass(frozen=True)
class FlowFeatureStep:
    matrix: np.ndarray
    auxiliary: np.ndarray
    valid: bool
    observed_packets: int
    flow_end: bool


def feature_spec(X: np.ndarray, expected: str | None = None) -> dict:
    if X.ndim != 3 or X.shape[-1] != 2 or expected not in (None, "wtcm"):
        raise ValueError(
            "Tempo WTCM requires timestamp/signed-length pairs. "
            "Prepare them with python -m mywf.unified_data build."
        )
    from mywf.wtcm import DEFAULT_WTCM

    return dict(
        feature_type="wtcm",
        input_channels=DEFAULT_WTCM.channels,
        feature_width=DEFAULT_WTCM.max_matrix_len,
        wtcm_config=asdict(DEFAULT_WTCM),
        wtcm_adapter="packet_checkpoint_delta_v1",
    )


def build_flow_features(row: np.ndarray) -> FlowFeatures:
    from mywf.wtcm import build_flow_wtcm_features

    return build_flow_wtcm_features(row)


def extract_dir_sequence(row: np.ndarray) -> np.ndarray:
    """Read directions from signed timestamps or original packet lengths."""
    values = np.asarray(row)
    if values.ndim == 2 and values.shape[1] == 2:
        values = values[:, 1]
    elif values.ndim != 1:
        raise ValueError("Expected a signed trace or timestamp/signed-length pairs")
    zero_pos = np.flatnonzero(values == 0)
    valid = values[:int(zero_pos[0])] if len(zero_pos) else values
    return np.where(valid > 0, 1, -1).astype(np.int8)


def dir_sequence_at_checkpoint(row: np.ndarray, checkpoint_packets: int, max_len: int) -> np.ndarray:
    """Get DIR sequence truncated at checkpoint, zero-padded to max_len."""
    dirs = extract_dir_sequence(row)
    length = min(len(dirs), checkpoint_packets, max_len)
    result = np.zeros(max_len, dtype=np.float32)
    result[:length] = dirs[:length]
    return result
