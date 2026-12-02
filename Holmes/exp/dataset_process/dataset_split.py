import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from WFlib.tools.npz_io import (
    open_npz_memmap,
    read_member_metadata,
    validate_xy_npz,
    write_npz_rows,
)


FIX_SEED = 2026


def split_indices(y, use_stratify=True, seed=FIX_SEED):
    """Return reproducible train/valid/test indices in legacy output order."""
    labels = np.asarray(y)
    indices = np.arange(labels.shape[0])
    stratify = labels if use_stratify else None
    train, test = train_test_split(
        indices,
        train_size=0.9,
        random_state=seed,
        stratify=stratify,
    )
    train_stratify = labels[train] if use_stratify else None
    train, valid = train_test_split(
        train,
        train_size=0.9,
        random_state=seed,
        stratify=train_stratify,
    )
    return {"train": train, "valid": valid, "test": test}


def _indexed_rows(array, indices, description=None, progress=False):
    values = indices
    if progress:
        from tqdm import tqdm

        values = tqdm(indices, desc=description)
    for index in values:
        yield array[index]


def write_split(
    input_path,
    output_path,
    indices,
    progress=False,
):
    """Write one indexed dataset split without creating an indexed X copy."""
    with (
        open_npz_memmap(input_path, "X") as X,
        open_npz_memmap(input_path, "y") as y,
    ):
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same sample count")
        x_shape = (len(indices), *X.shape[1:])
        y_shape = (len(indices), *y.shape[1:])
        write_npz_rows(
            output_path,
            x_shape,
            X.dtype,
            _indexed_rows(
                X,
                indices,
                description=f"{Path(output_path).stem} X",
                progress=progress,
            ),
            y_shape,
            y.dtype,
            _indexed_rows(y, indices),
        )


def _validate_continuous_labels(y):
    unique_labels = np.unique(y)
    if unique_labels.size == 0:
        raise ValueError("Dataset labels must not be empty")
    expected = np.arange(unique_labels.size)
    if not np.array_equal(unique_labels, expected):
        raise AssertionError("Labels are not continuous")


def _is_valid_split(
    path,
    x_shape,
    y_shape,
    x_dtype,
    y_dtype,
):
    if not validate_xy_npz(path, x_shape, y_shape):
        return False
    return (
        read_member_metadata(path, "X").dtype == np.dtype(x_dtype)
        and read_member_metadata(path, "y").dtype == np.dtype(y_dtype)
    )


def run_split(
    input_path,
    output_dir,
    use_stratify=True,
    seed=FIX_SEED,
    progress=False,
):
    """Split an NPZ dataset and stream each output archive to disk."""
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"{input_path} does not exist!")
    output_dir.mkdir(parents=True, exist_ok=True)

    with open_npz_memmap(input_path, "y") as y:
        _validate_continuous_labels(y)
        indices_by_name = split_indices(y, use_stratify, seed)

    outputs = {}
    with (
        open_npz_memmap(input_path, "X") as X,
        open_npz_memmap(input_path, "y") as y,
    ):
        x_trailing_shape = X.shape[1:]
        y_trailing_shape = y.shape[1:]
        x_dtype = X.dtype
        y_dtype = y.dtype
        for name, indices in indices_by_name.items():
            print(
                f"{name.capitalize()}: "
                f"X = {(len(indices), *x_trailing_shape)}, "
                f"y = {(len(indices), *y_trailing_shape)}"
            )

    for name, indices in indices_by_name.items():
        output_path = output_dir / f"{name}.npz"
        x_shape = (len(indices), *x_trailing_shape)
        y_shape = (len(indices), *y_trailing_shape)
        if _is_valid_split(
            output_path,
            x_shape,
            y_shape,
            x_dtype,
            y_dtype,
        ):
            print(f"{output_path} has been generated.")
            outputs[name] = output_path
            continue
        write_split(
            input_path,
            output_path,
            indices,
            progress=progress,
        )
        outputs[name] = output_path
    return outputs


def _parse_bool(value):
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise argparse.ArgumentTypeError(
        f"expected True or False, got {value!r}"
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="WFlib")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Dataset name",
    )
    parser.add_argument(
        "--use_stratify",
        type=_parse_bool,
        default=True,
        help="Whether to use stratify",
    )
    parser.add_argument("--seed", type=int, default=FIX_SEED)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    input_path = Path("./datasets") / f"{args.dataset}.npz"
    output_dir = Path("./datasets") / args.dataset
    run_split(
        input_path,
        output_dir,
        use_stratify=args.use_stratify,
        seed=args.seed,
        progress=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
