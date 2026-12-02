import os
import zipfile

import numpy as np

from .npz_io import open_npz_memmap


def extract_temporal_row(sequence, feat_length=1000):
    """Extract the two-direction temporal histogram for one packet sequence."""
    if feat_length <= 0:
        raise ValueError("feat_length must be greater than zero")

    feature = np.zeros((2, feat_length), dtype=np.float32)
    absolute = np.abs(sequence)
    loading_time = absolute.max(initial=0)
    if loading_time == 0:
        return feature

    zero_positions = np.flatnonzero(sequence == 0)
    stop = zero_positions[0] if zero_positions.size else sequence.shape[0]
    packets = sequence[:stop]
    orders = np.minimum(
        (np.abs(packets) / (loading_time / feat_length)).astype(np.intp),
        feat_length - 1,
    )
    np.add.at(feature[0], orders[packets > 0], 1)
    np.add.at(feature[1], orders[packets < 0], 1)
    return feature


def _write_npy_header(stream, shape, dtype):
    np.lib.format.write_array_header_2_0(
        stream,
        {
            "descr": np.lib.format.dtype_to_descr(np.dtype(dtype)),
            "fortran_order": False,
            "shape": shape,
        },
    )


def _with_progress(values):
    try:
        from tqdm import tqdm
    except ImportError:
        return values
    return tqdm(values)


def write_temporal_npz(
    input_path,
    output_path,
    seq_len,
    feat_length=1000,
    progress_factory=None,
):
    """Stream temporal features from a stored input NPZ into an atomic NPZ."""
    if seq_len <= 0:
        raise ValueError("seq_len must be greater than zero")
    if feat_length <= 0:
        raise ValueError("feat_length must be greater than zero")

    output_path = os.fspath(output_path)
    temporary_path = f"{output_path}.tmp"
    progress_factory = progress_factory or _with_progress

    try:
        with (
            open_npz_memmap(input_path, "X") as X,
            open_npz_memmap(input_path, "y") as y,
        ):
            if X.shape[0] != y.shape[0]:
                raise ValueError("X and y must have the same sample count")
            if X.ndim < 2:
                raise ValueError("X must contain a sequence dimension")

            output_shape = (X.shape[0], 2, feat_length)
            aligned_length = min(seq_len, X.shape[-1])
            with zipfile.ZipFile(
                temporary_path,
                "w",
                compression=zipfile.ZIP_STORED,
                allowZip64=True,
            ) as archive:
                with archive.open("X.npy", "w", force_zip64=True) as stream:
                    _write_npy_header(stream, output_shape, np.float32)
                    for index in progress_factory(range(X.shape[0])):
                        row = extract_temporal_row(
                            X[index, :aligned_length],
                            feat_length,
                        )
                        stream.write(row.tobytes(order="C"))

                with archive.open("y.npy", "w", force_zip64=True) as stream:
                    np.lib.format.write_array(
                        stream,
                        np.asarray(y),
                        allow_pickle=False,
                    )

        os.replace(temporary_path, output_path)
        return output_shape
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
