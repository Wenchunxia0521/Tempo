from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np

from .npz_io import open_npz_memmap, write_npz_rows


def align_row(row, seq_len):
    """Align one sample along its last axis without touching other samples."""
    if seq_len <= 0:
        raise ValueError("seq_len must be greater than zero")
    current_length = row.shape[-1]
    if current_length >= seq_len:
        return np.asarray(row[..., :seq_len])

    output = np.zeros(
        (*row.shape[:-1], seq_len),
        dtype=row.dtype,
    )
    output[..., :current_length] = row
    return output


def bounded_ordered_map(
    processor,
    rows,
    num_rows,
    num_workers,
    max_pending=None,
):
    """Run row processors in parallel with bounded, source-ordered results."""
    if num_workers <= 0:
        raise ValueError("num_workers must be greater than zero")
    if num_rows < 0:
        raise ValueError("num_rows must not be negative")
    if num_rows == 0:
        return

    worker_count = min(num_workers, num_rows)
    pending_limit = max_pending or worker_count * 2
    if pending_limit <= 0:
        raise ValueError("max_pending must be greater than zero")
    pending_limit = min(pending_limit, num_rows)
    row_iterator = enumerate(rows)
    pending = {}
    buffered = {}
    next_output = 0

    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        try:
            while len(pending) + len(buffered) < pending_limit:
                try:
                    index, row = next(row_iterator)
                except StopIteration:
                    break
                future = executor.submit(processor, index, row)
                pending[future] = index

            while pending:
                completed, _ = wait(
                    tuple(pending),
                    return_when=FIRST_COMPLETED,
                )
                for future in completed:
                    submitted_index = pending.pop(future)
                    result_index, result = future.result()
                    if result_index != submitted_index:
                        raise ValueError(
                            "Feature worker returned index "
                            f"{result_index}; expected {submitted_index}"
                        )
                    buffered[result_index] = result

                while next_output in buffered:
                    yield buffered.pop(next_output)
                    next_output += 1

                while len(pending) + len(buffered) < pending_limit:
                    try:
                        index, row = next(row_iterator)
                    except StopIteration:
                        break
                    future = executor.submit(processor, index, row)
                    pending[future] = index

            while next_output in buffered:
                yield buffered.pop(next_output)
                next_output += 1
            if next_output != num_rows:
                raise ValueError(
                    f"Feature row iterator produced {next_output} rows; "
                    f"expected {num_rows}"
                )
        finally:
            for future in pending:
                future.cancel()


def _aligned_rows(X, seq_len, row_transform):
    for index in range(X.shape[0]):
        row = align_row(X[index], seq_len)
        if row_transform is not None:
            row = row_transform(row)
        yield row


def write_feature_npz(
    input_path,
    output_path,
    seq_len,
    processor,
    trailing_shape,
    output_dtype,
    num_workers=4,
    max_pending=None,
    row_transform=None,
    progress=True,
):
    """Extract rows in a bounded worker pool and stream them into an NPZ."""
    with (
        open_npz_memmap(input_path, "X") as X,
        open_npz_memmap(input_path, "y") as y,
    ):
        if X.ndim < 2:
            raise ValueError("X must contain a sequence dimension")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same sample count")

        feature_rows = bounded_ordered_map(
            processor,
            _aligned_rows(X, seq_len, row_transform),
            X.shape[0],
            num_workers,
            max_pending=max_pending,
        )
        if progress:
            from tqdm import tqdm

            feature_rows = tqdm(
                feature_rows,
                total=X.shape[0],
                desc="features",
            )

        output_shape = (X.shape[0], *tuple(trailing_shape))
        write_npz_rows(
            output_path,
            output_shape,
            output_dtype,
            feature_rows,
            y.shape,
            y.dtype,
            iter(y),
        )
    return output_shape
