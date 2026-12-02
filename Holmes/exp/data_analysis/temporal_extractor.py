import argparse
import os
import zipfile

from WFlib.tools.temporal_io import open_npz_memmap, write_temporal_npz


def build_parser():
    parser = argparse.ArgumentParser(
        description="Temporal feature extraction of Holmes"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Dataset name",
    )
    parser.add_argument(
        "--seq_len",
        type=int,
        default=5000,
        help="Input sequence length",
    )
    parser.add_argument(
        "--in_file",
        type=str,
        default="train",
        help="Input file name",
    )
    return parser


def _is_complete_temporal_output(output_file):
    try:
        with (
            open_npz_memmap(output_file, "X") as X,
            open_npz_memmap(output_file, "y") as y,
        ):
            return (
                X.ndim == 3
                and X.shape[1:] == (2, 1000)
                and y.ndim >= 1
                and X.shape[0] == y.shape[0]
            )
    except (
        EOFError,
        IndexError,
        KeyError,
        OSError,
        ValueError,
        zipfile.BadZipFile,
    ):
        return False


def main(argv=None):
    args = build_parser().parse_args(argv)
    in_path = os.path.join("./datasets", args.dataset)
    if not os.path.exists(in_path):
        raise FileNotFoundError(
            f"The dataset path does not exist: {in_path}"
        )

    input_file = os.path.join(in_path, f"{args.in_file}.npz")
    output_file = os.path.join(
        in_path,
        f"temporal_{args.in_file}.npz",
    )
    if os.path.exists(output_file) and _is_complete_temporal_output(
        output_file
    ):
        print(f"{output_file} has been generated.")
        return
    if os.path.exists(output_file):
        print(f"{output_file} is incomplete and will be regenerated.")

    output_shape = write_temporal_npz(
        input_file,
        output_file,
        args.seq_len,
    )
    print("Shape of temporal_X:", output_shape)


if __name__ == "__main__":
    main()
