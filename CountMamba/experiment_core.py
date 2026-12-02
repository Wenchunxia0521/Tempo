"""NumPy-only WTCM, first-decision accounting and paired risk calibration.

The neural networks remain the complete upstream CountMamba implementations.
This module can be tested without importing CUDA or training a substitute model.
"""
from dataclasses import dataclass
import math

import numpy as np


def position_index(index, num_patches):
    if index < 0 or num_patches < 1:
        raise ValueError('model positions must be nonnegative with a positive model length')
    return min(int(index), int(num_patches)-1)


@dataclass(frozen=True)
class WTCMConfig:
    maximum_load_time: float = 120.0
    max_matrix_len: int = 2700
    maximum_cell_number: int = 2
    time_interval_threshold: float = 0.1
    log_transform: bool = True

    def __post_init__(self):
        if self.maximum_load_time <= 0 or not math.isfinite(self.maximum_load_time):
            raise ValueError('maximum_load_time must be positive and finite')
        if self.max_matrix_len < 6 or self.max_matrix_len % 6:
            raise ValueError('max_matrix_len must be a positive multiple of six')
        if self.maximum_cell_number < 0 or self.time_interval_threshold < 0:
            raise ValueError('cell and time thresholds must be nonnegative')

    @property
    def width(self):
        return self.maximum_load_time / self.max_matrix_len

    @property
    def channels(self):
        return 2 * (self.maximum_cell_number + 2)


def validate_pairs(pairs):
    data = np.asarray(pairs, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != 2:
        raise ValueError('expected timestamp and signed packet length pairs')
    padding = np.flatnonzero(np.all(data == 0, axis=1))
    if len(padding):
        if np.any(data[padding[0]:] != 0):
            raise ValueError('padding must be trailing')
        data = data[:padding[0]]
    if not len(data) or not np.all(np.isfinite(data)) or np.any(data[:, 0] < 0) or np.any(data[:, 1] == 0):
        raise ValueError('nonempty finite timestamp/length observations are required')
    differences = np.diff(data[:, 0])
    if np.any(differences < -1e-4):
        raise ValueError('timestamp regression exceeds capture-jitter tolerance')
    if np.any(differences < 0):
        data = data.copy()
        data[:, 0] = np.maximum.accumulate(data[:, 0])
    return data


class _MatrixState:
    def __init__(self, config):
        self.config = config
        self.matrix = np.zeros((config.channels, config.max_matrix_len), dtype=np.float32)
        self.last_bin = 0
        self.last_time = None

    def add(self, timestamp, signed_length):
        cfg = self.config
        column = min(int(math.floor(timestamp / cfg.width)), cfg.max_matrix_len - 1)
        size = min(int(abs(signed_length) // 512), cfg.maximum_cell_number)
        row = 2 * size + int(signed_length > 0)
        self.matrix[row, column] += 1
        if self.last_time is None or column != self.last_bin:
            self.matrix[-2, column] = column - self.last_bin
            self.matrix[-1, column] += 1
        elif timestamp - self.last_time > cfg.width * cfg.time_interval_threshold:
            self.matrix[-1, column] += 1
        self.last_time, self.last_bin = timestamp, column


def count_matrix(pairs, config):
    data = validate_pairs(pairs)
    bins = np.minimum(np.floor(data[:, 0]/config.width).astype(np.int64), config.max_matrix_len-1)
    sizes = np.minimum((np.abs(data[:, 1])//512).astype(np.int64), config.maximum_cell_number)
    rows = 2*sizes + (data[:, 1] > 0).astype(np.int64)
    matrix = np.zeros((config.channels, config.max_matrix_len), dtype=np.float32)
    np.add.at(matrix, (rows, bins), 1)
    new_bin = np.r_[True, np.diff(bins) != 0]
    unique_bins = bins[new_bin]
    matrix[-2, unique_bins] = np.diff(np.r_[0, unique_bins])
    new_burst = new_bin | np.r_[False, np.diff(data[:, 0]) > config.width*config.time_interval_threshold]
    np.add.at(matrix[-1], bins[new_burst], 1)
    return matrix, int(bins[-1])


@dataclass(frozen=True)
class Observation:
    features: np.ndarray
    position: int
    commit: bool
    packets: int
    terminal: bool
    timestamp: float


def iter_observations(pairs, config):
    """Yield upstream six-window steps, plus the true terminal partial step.

    Overflow arrivals accumulate in the final WTCM column. Re-evaluating its
    final group does not commit a second copy of that group to model state.
    Window boundaries precede arrivals with exactly the boundary timestamp.
    """
    data = validate_pairs(pairs)
    state = _MatrixState(config)
    packet_count = 0
    group_width = 6 * config.width
    endpoint = float(data[-1, 0])
    group = 1
    while group * group_width <= endpoint:
        boundary = group * group_width
        while packet_count < len(data) and data[packet_count, 0] < boundary:
            state.add(*data[packet_count])
            packet_count += 1
        position = min(group - 1, config.max_matrix_len // 6 - 1)
        start = position * 6
        yield Observation(state.matrix[:, start:start+6].copy(), position,
                          position < config.max_matrix_len // 6 - 1,
                          packet_count, False, boundary)
        group += 1
    while packet_count < len(data):
        state.add(*data[packet_count])
        packet_count += 1
    # Use exactly the WTCM packet-bin definition, not a second floating-point
    # floor division by six windows (which disagrees at values such as 13.6).
    terminal_bin = min(int(math.floor(endpoint/config.width)), config.max_matrix_len-1)
    position = terminal_bin // 6
    start = position * 6
    yield Observation(state.matrix[:, start:start+6].copy(), position,
                      position < config.max_matrix_len // 6 - 1,
                      packet_count, True, endpoint)


@dataclass(frozen=True)
class FlowOutput:
    sample_id: int
    label: int
    predictions: np.ndarray
    scores: np.ndarray
    packets: np.ndarray

    def __post_init__(self):
        arrays = [np.asarray(self.predictions), np.asarray(self.scores), np.asarray(self.packets)]
        if any(a.ndim != 1 or not len(a) for a in arrays) or len({len(a) for a in arrays}) != 1:
            raise ValueError('each flow needs aligned, nonempty step arrays')
        if not np.all(np.isfinite(arrays[1])) or np.any((arrays[1] < 0) | (arrays[1] > 1)):
            raise ValueError('confidence scores must be finite probabilities')
        if np.any(arrays[2] < 1) or np.any(np.diff(arrays[2]) < 0):
            raise ValueError('packet costs must be positive and nondecreasing')
        if self.label < 0 or np.any(arrays[0] < 0):
            raise ValueError('class labels must be nonnegative')


@dataclass(frozen=True)
class OutcomeMatrix:
    predictions: np.ndarray
    packets: np.ndarray
    errors: np.ndarray
    terminal_errors: np.ndarray


def outcome_matrix(flows, thresholds):
    predictions = np.empty((len(thresholds), len(flows)), dtype=np.int64)
    packets = np.empty_like(predictions)
    end_errors = np.empty(len(flows), dtype=np.float64)
    errors = np.empty_like(predictions, dtype=np.float64)
    for column, flow in enumerate(flows):
        end_errors[column] = flow.predictions[-1] != flow.label
        for row, threshold in enumerate(thresholds):
            # Only nonterminal crossings are early decisions; final prediction
            # is always available regardless of its confidence.
            matches = np.flatnonzero(flow.scores[:-1] >= threshold) if threshold is not None else []
            step = int(matches[0]) if len(matches) else len(flow.scores) - 1
            predictions[row, column] = flow.predictions[step]
            packets[row, column] = flow.packets[step]
            errors[row, column] = flow.predictions[step] != flow.label
    return OutcomeMatrix(predictions, packets, errors, end_errors)
