# Generates traffic aggregation features from the Holmes paper.
import argparse
from functools import partial
from pathlib import Path

import numpy as np

from WFlib.tools import data_processor
from WFlib.tools.feature_io import write_feature_npz
from WFlib.tools.npz_io import (
    read_member_metadata,
    validate_xy_npz,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Feature extraction")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--seq_len", type=int, default=5000)
    parser.add_argument("--in_file", type=str, default="train")
    parser.add_argument("--num_workers", type=int, default=4)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    input_dir = Path("./datasets") / args.dataset
    if not input_dir.exists():
        raise FileNotFoundError(
            f"The dataset path does not exist: {input_dir}"
        )
    input_path = input_dir / f"{args.in_file}.npz"
    output_path = input_dir / f"taf_{args.in_file}.npz"
    x_metadata = read_member_metadata(input_path, "X")
    y_metadata = read_member_metadata(input_path, "y")
    expected_x_shape = (x_metadata.shape[0], 3, 2, 2000)
    if (
        validate_xy_npz(
            output_path,
            expected_x_shape,
            y_metadata.shape,
        )
        and read_member_metadata(output_path, "X").dtype
        == np.dtype(np.float32)
        and read_member_metadata(output_path, "y").dtype
        == y_metadata.dtype
    ):
        print(f"{output_path} has been generated.")
        return 0

    output_shape = write_feature_npz(
        input_path,
        output_path,
        args.seq_len,
        partial(
            data_processor.process_TAF,
            interval=40,
            max_len=2000,
        ),
        (3, 2, 2000),
        np.float32,
        num_workers=args.num_workers,
    )
    print(
        f"{args.in_file} process done: "
        f"X = {output_shape}, y = {y_metadata.shape}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
