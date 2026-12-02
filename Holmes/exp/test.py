import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch

from WFlib import models
from WFlib.tools import data_processor, model_utils


FIX_SEED = 2026


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="WFlib")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--num_tabs", type=int, default=1)
    parser.add_argument("--scenario", type=str, default="Closed-world")
    parser.add_argument("--valid_file", type=str, default="valid")
    parser.add_argument("--test_file", type=str, default="test")
    parser.add_argument("--feature", type=str, default="DIR")
    parser.add_argument("--seq_len", type=int, default=5000)
    parser.add_argument("--num_workers", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--eval_method", type=str, default="common")
    parser.add_argument(
        "--eval_metrics",
        nargs="+",
        required=True,
        type=str,
    )
    parser.add_argument("--log_path", type=str, default="./logs/")
    parser.add_argument("--checkpoints", type=str, default="./checkpoints/")
    parser.add_argument("--load_name", type=str, default="base")
    parser.add_argument("--result_file", type=str, default="result")
    parser.add_argument("--seed", type=int, default=FIX_SEED)
    return parser.parse_args(argv)


def _seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main(argv=None):
    args = parse_args(argv)
    _seed_everything(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise AssertionError(
            f"The specified device {args.device} does not exist"
        )
    device = torch.device(args.device)

    input_dir = Path("./datasets") / args.dataset
    if not input_dir.exists():
        raise FileNotFoundError(
            f"The dataset path does not exist: {input_dir}"
        )
    log_dir = Path(args.log_path) / args.dataset / args.model
    checkpoint_dir = Path(args.checkpoints) / args.dataset / args.model
    log_dir.mkdir(parents=True, exist_ok=True)
    output_file = log_dir / f"{args.result_file}.json"

    test_path = input_dir / f"{args.test_file}.npz"
    valid_path = input_dir / f"{args.valid_file}.npz"
    print(f"loading test file: {test_path}")
    valid_iter = data_processor.load_file_iter(
        valid_path,
        args.feature,
        args.seq_len,
        args.batch_size,
        is_train=False,
        num_workers=args.num_workers,
        num_tabs=args.num_tabs,
    )
    test_iter = data_processor.load_file_iter(
        test_path,
        args.feature,
        args.seq_len,
        args.batch_size,
        is_train=False,
        num_workers=args.num_workers,
        num_tabs=args.num_tabs,
    )

    try:
        num_classes = test_iter.dataset.num_classes
        valid_shape = tuple(valid_iter.dataset[0][0].shape)
        test_shape = tuple(test_iter.dataset[0][0].shape)
        print(
            f"Valid: X={(len(valid_iter.dataset), *valid_shape)}, "
            f"y={valid_iter.dataset.y_shape}"
        )
        print(
            f"Test: X={(len(test_iter.dataset), *test_shape)}, "
            f"y={test_iter.dataset.y_shape}"
        )
        print(f"num_classes: {num_classes}")

        model = getattr(models, args.model)(num_classes)
        model.load_state_dict(
            torch.load(
                checkpoint_dir / f"{args.load_name}.pth",
                map_location="cpu",
            )
        )
        model.to(device)

        model_utils.model_eval(
            model,
            test_iter,
            valid_iter,
            args.eval_method,
            args.eval_metrics,
            os.fspath(output_file),
            num_classes,
            os.fspath(checkpoint_dir),
            args.scenario,
            args.num_tabs,
            device,
        )
    finally:
        test_iter.dataset.close()
        valid_iter.dataset.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
