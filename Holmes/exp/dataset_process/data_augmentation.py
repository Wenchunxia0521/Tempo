# Offline data augmentation method of Holmes.
# Details can be found in https://arxiv.org/pdf/2407.00918
import argparse
from pathlib import Path

import numpy as np

from WFlib.tools.npz_io import (
    open_npz_memmap,
    read_member_metadata,
    validate_xy_npz,
    write_npz_rows,
)


FIX_SEED = 2026


def _progress_indices(count, enabled):
    indices = range(count)
    if not enabled:
        return indices
    from tqdm import tqdm

    return tqdm(indices, desc="augment X")


def _augmented_x_rows(
    X,
    y,
    num_aug,
    effective_ranges,
    rng,
    progress,
):
    feature_length = X.shape[1]
    for index in _progress_indices(X.shape[0], progress):
        row = X[index]
        absolute_row = np.abs(row)
        label = y[index]
        loading_time = absolute_row.max()

        for _ in range(num_aug):
            lower, upper = effective_ranges[label]
            percentage = rng.randint(lower, upper)
            threshold = loading_time * percentage / 100
            valid_length = np.count_nonzero(
                (absolute_row > 0) & (absolute_row <= threshold)
            )
            augmented = np.zeros(feature_length, dtype=X.dtype)
            augmented[:valid_length] = row[:valid_length]
            yield augmented

        yield row


def _augmented_y_rows(y, num_aug):
    for label in y:
        for _ in range(num_aug + 1):
            yield label


def _validate_effective_ranges(labels, effective_ranges):
    for label in np.unique(labels):
        numeric_label = float(label)
        if (
            not np.isfinite(numeric_label)
            or not numeric_label.is_integer()
        ):
            raise ValueError(
                f"Dataset label {label!r} is not a finite integer class"
            )
        class_index = int(numeric_label)
        if class_index not in effective_ranges:
            raise ValueError(
                f"Missing effective range for label {class_index}"
            )

        bounds = effective_ranges[class_index]
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise ValueError(
                f"Invalid effective range for label {class_index}: "
                f"expected two bounds, got {bounds!r}"
            )
        lower_value, upper_value = bounds
        try:
            lower_number = float(lower_value)
            upper_number = float(upper_value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid effective range for label {class_index}: "
                f"{bounds!r}"
            ) from error
        if (
            not np.isfinite(lower_number)
            or not np.isfinite(upper_number)
            or not lower_number.is_integer()
            or not upper_number.is_integer()
        ):
            raise ValueError(
                f"Invalid effective range for label {class_index}: "
                f"{bounds!r}"
            )

        lower = int(lower_number)
        upper = int(upper_number)
        if not 0 <= lower < upper <= 101:
            raise ValueError(
                f"Invalid effective range for label {class_index}: "
                f"expected 0 <= lower < upper <= 101, got "
                f"({lower}, {upper})"
            )


def generate_augmentation(
    input_path,
    output_path,
    effective_ranges,
    num_aug=2,
    seed=FIX_SEED,
    progress=True,
):
    """Stream augmented traces to an atomic NPZ archive."""
    if num_aug < 0:
        raise ValueError("num_aug must not be negative")
    with (
        open_npz_memmap(input_path, "X") as X,
        open_npz_memmap(input_path, "y") as y,
    ):
        if X.ndim != 2:
            raise ValueError("Augmentation expects a two-dimensional X")
        if y.ndim != 1:
            raise ValueError("Augmentation expects one label per sample")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same sample count")

        _validate_effective_ranges(y, effective_ranges)

        output_count = X.shape[0] * (num_aug + 1)
        output_shape = (output_count, X.shape[1])
        label_shape = (output_count,)
        write_npz_rows(
            output_path,
            output_shape,
            X.dtype,
            _augmented_x_rows(
                X,
                y,
                num_aug,
                effective_ranges,
                np.random.RandomState(seed),
                progress,
            ),
            label_shape,
            y.dtype,
            _augmented_y_rows(y, num_aug),
        )
    return output_shape, label_shape


def calculate_effective_ranges(temporal_data):
    temporal_data = np.asarray(temporal_data)
    if (
        temporal_data.ndim != 2
        or temporal_data.shape[0] == 0
        or temporal_data.shape[1] == 0
    ):
        raise ValueError(
            "Attribution values must be a non-empty 2D array"
        )

    effective_ranges = {}
    feature_count = temporal_data.shape[1]
    for web, values in enumerate(temporal_data):
        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"Attribution values for class {web} contain "
                "non-finite values"
            )
        magnitudes = np.abs(
            values.astype(np.float64, copy=False)
        )
        total_magnitude = magnitudes.sum()
        if total_magnitude <= 0:
            raise ValueError(
                f"Attribution values for class {web} have zero "
                "total magnitude"
            )

        cumulative = np.cumsum(magnitudes) / total_magnitude
        lower = (
            np.searchsorted(cumulative, 0.3, side="right")
            * 100
            // feature_count
        )
        upper = (
            np.searchsorted(cumulative, 0.6, side="right")
            * 100
            // feature_count
        )
        lower = int(lower)
        upper = min(101, max(int(upper), lower + 1))
        effective_ranges[web] = (lower, upper)
    return effective_ranges


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="WFlib")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--in_file", type=str, default="train")
    parser.add_argument(
        "--checkpoints",
        type=str,
        default="./checkpoints/",
    )
    parser.add_argument(
        "--attr_method",
        type=str,
        default="DeepLiftShap",
        help="Feature attribution method",
    )
    parser.add_argument("--seed", type=int, default=FIX_SEED)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    input_dir = Path("./datasets") / args.dataset
    input_path = input_dir / f"{args.in_file}.npz"
    output_path = input_dir / f"aug_{args.in_file}.npz"
    attr_path = (
        Path(args.checkpoints)
        / args.dataset
        / args.model
        / f"attr_{args.attr_method}.npz"
    )

    with np.load(attr_path) as attribution:
        effective_ranges = calculate_effective_ranges(
            attribution["attr_values"]
        )

    x_metadata = read_member_metadata(input_path, "X")
    y_metadata = read_member_metadata(input_path, "y")
    expected_count = x_metadata.shape[0] * 3
    expected_x_shape = (expected_count, *x_metadata.shape[1:])
    expected_y_shape = (expected_count, *y_metadata.shape[1:])
    if (
        validate_xy_npz(
            output_path,
            expected_x_shape,
            expected_y_shape,
        )
        and read_member_metadata(output_path, "X").dtype
        == x_metadata.dtype
        and read_member_metadata(output_path, "y").dtype
        == y_metadata.dtype
    ):
        print(f"{output_path} has been generated.")
        return 0

    generate_augmentation(
        input_path,
        output_path,
        effective_ranges,
        num_aug=2,
        seed=args.seed,
        progress=True,
    )
    print(f"Generate {output_path} done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
