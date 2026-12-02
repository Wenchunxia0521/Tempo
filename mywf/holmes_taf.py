"""Vectorized Holmes TAF with the official float32 grid and burst semantics.

No feature or embedding cache is kept: each call uses only its supplied prefix.
The original process_TAF remains available in Holmes as the reference oracle.
"""
import numpy as np


def process_taf_fast(sequence, interval=40, max_len=2000):
    packets = np.trim_zeros(sequence, "fb").astype(np.float32, copy=True)
    packets *= np.float32(1000)
    taf = np.zeros((3, 2, max_len), dtype=np.float32)
    if not len(packets):
        return taf
    times = np.abs(packets)
    assert np.all(packets != 0), "Array contains zero!"

    # Match scalar float promotion in the installed NumPy (1.x and 2.x differ).
    # A boundary packet belongs to the following window (side='left').
    edge_dtype = np.asarray(times[0] + interval).dtype
    edges = times[0] + (np.arange(1, max_len) * interval).astype(edge_dtype)
    if np.any(times[1:] < times[:-1]):
        # Legacy fixed-prefix inputs can retain tiny timestamp regressions.
        # Reproduce the original scalar searches; do not reorder their packets.
        ends = np.array([np.searchsorted(times, times[0] + k * interval)
                         for k in range(1, max_len)], dtype=np.int64)
    else:
        ends = np.searchsorted(times, edges, side="left")
    lengths_per_bin = np.diff(np.r_[0, ends, len(packets)])
    assert np.all(lengths_per_bin >= 0), "Window positions must be ordered"
    bins = np.repeat(np.arange(max_len), lengths_per_bin)
    positive = packets > 0
    for direction, selected in enumerate((positive, ~positive)):
        taf[0, direction] = np.bincount(bins[selected], minlength=max_len)

    # A burst ends at either a direction change or a window boundary.
    starts = np.flatnonzero(np.r_[True, (positive[1:] != positive[:-1])
                                 | (bins[1:] != bins[:-1])])
    lengths = np.diff(np.r_[starts, len(packets)])
    for direction, selected in enumerate((positive[starts], ~positive[starts])):
        burst_bins = bins[starts[selected]]
        counts = np.bincount(burst_bins, minlength=max_len)
        totals = np.bincount(burst_bins, weights=lengths[selected], minlength=max_len)
        taf[1, direction] = counts
        # The official agg_interval computes integer burst means in float64,
        # then casts to float32. Never average previously averaged windows.
        taf[2, direction] = np.divide(totals, counts, out=np.zeros(max_len), where=counts > 0)
    return taf
