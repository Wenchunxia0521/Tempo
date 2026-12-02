"""CountMamba WTCM channels adapted to Tempo's packet checkpoints.

Each tensor contains only new packets on the ORIGINAL fixed time grid. The
preceding packet supplies bin/burst context; old packets never re-enter the CNN.
This is a delta adapter, not CountMamba's six-time-window inference schedule.
"""
from __future__ import annotations

import numpy as np

from CountMamba.experiment_core import WTCMConfig, validate_pairs
from mywf.data import PACKET_CHECKPOINTS
from mywf.features import FlowFeatures, FlowFeatureStep


DEFAULT_WTCM = WTCMConfig()


def _step(data: np.ndarray, step: int, config: WTCMConfig) -> FlowFeatureStep:
    if not 0 <= step < len(PACKET_CHECKPOINTS):
        raise ValueError('step is outside PACKET_CHECKPOINTS')
    length = min(len(data), PACKET_CHECKPOINTS[-1])
    start = min(0 if step == 0 else PACKET_CHECKPOINTS[step - 1], length)
    stop = min(PACKET_CHECKPOINTS[step], length)
    matrix = np.zeros((config.channels, config.max_matrix_len), dtype=np.float32)
    if stop <= start:
        return FlowFeatureStep(matrix, np.zeros(3, dtype=np.float32), False, 0, False)

    chunk = data[start:stop]
    # Include just the preceding packet as context, never as a counted arrival.
    context = data[max(0, start - 1):stop]
    # Clamp in floating point before casting, including extremely late arrivals.
    bins = np.minimum(np.floor(context[:, 0] / config.width), config.max_matrix_len - 1).astype(np.int64)
    first = 1 if start else 0
    current_bins = bins[first:]
    sizes = np.minimum(np.abs(chunk[:, 1]) // 512, config.maximum_cell_number).astype(np.int64)
    rows = 2 * sizes + (chunk[:, 1] > 0)
    np.add.at(matrix, (rows, current_bins), 1)

    previous_bins = np.r_[0, bins[:-1]][first:]
    new_bin = current_bins != previous_bins
    if not start:
        new_bin[0] = True
    matrix[-2, current_bins[new_bin]] = (current_bins - previous_bins)[new_bin]
    elapsed = np.r_[0., np.diff(context[:, 0])][first:]
    new_burst = new_bin | (elapsed > config.width * config.time_interval_threshold)
    np.add.at(matrix[-1], current_bins[new_burst], 1)
    if config.log_transform:
        np.log1p(matrix, out=matrix)
    duration = float(chunk[-1, 0] - chunk[0, 0])
    auxiliary = np.log1p([max(duration, 0.), stop - start, stop]).astype(np.float32)
    return FlowFeatureStep(matrix, auxiliary, True, stop, stop == length)


def build_flow_wtcm_step(pairs, step: int, config: WTCMConfig = DEFAULT_WTCM) -> FlowFeatureStep:
    """One incremental packet block, with earlier bin/burst boundary context."""
    return _step(validate_pairs(pairs), step, config)


def build_flow_wtcm_features(pairs, config: WTCMConfig = DEFAULT_WTCM) -> FlowFeatures:
    """Nine incremental blocks, including a real partial terminal block."""
    data = validate_pairs(pairs)
    steps = [_step(data, step, config) for step in range(len(PACKET_CHECKPOINTS))]
    return FlowFeatures(
        matrix=np.stack([item.matrix for item in steps]),
        auxiliary=np.stack([item.auxiliary for item in steps]),
        valid_mask=np.array([item.valid for item in steps], dtype=np.bool_),
        observed_packets=np.array([item.observed_packets for item in steps], dtype=np.int64),
        flow_end=np.array([item.flow_end for item in steps], dtype=np.bool_),
    )
