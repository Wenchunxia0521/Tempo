import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch

from WFlib import models
from WFlib.tools import analyzer
from WFlib.tools.npz_dataset import (
    NpzDataset,
    select_class_samples,
)


FIX_SEED = 2026


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Feature attribution")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--attr_method", type=str, default="DeepLiftShap")
    parser.add_argument("--in_file", type=str, default="train")
    parser.add_argument("--feature", type=str, default="DIR")
    parser.add_argument("--seq_len", type=int, default=5000)
    parser.add_argument("--num_workers", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--input_batch_size", type=int, default=1)
    parser.add_argument("--baseline_batch_size", type=int, default=8)
    parser.add_argument("--checkpoints", type=str, default="./checkpoints/")
    parser.add_argument("--save_name", type=str, default="base")
    parser.add_argument("--seed", type=int, default=FIX_SEED)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise AssertionError(
            f"The specified device {args.device} does not exist"
        )
    device = torch.device(args.device)
    input_dir = Path("./datasets") / args.dataset
    checkpoint_dir = (
        Path(args.checkpoints) / args.dataset / args.model
    )
    output_file = checkpoint_dir / f"attr_{args.attr_method}.npz"
    if not os.path.exists(input_dir):
        raise FileNotFoundError(
            f"The dataset path does not exist: {input_dir}"
        )
    if os.path.exists(output_file):
        print(f"{output_file} has been generated.")
        return 0

    dataset = NpzDataset(
        input_dir / f"{args.in_file}.npz",
        args.feature,
        args.seq_len,
    )
    try:
        num_classes = dataset.num_classes
        valid_X, valid_y = select_class_samples(
            dataset,
            num_classes,
            samples_per_class=12,
            minimum_per_class=3,
        )
    finally:
        dataset.close()

    print(f"Valid selection: X={valid_X.shape}, y={valid_y.shape}")
    print(f"num_classes: {num_classes}")
    model = getattr(models, args.model)(num_classes)
    model.load_state_dict(
        torch.load(
            checkpoint_dir / f"{args.save_name}.pth",
            map_location="cpu",
        )
    )
    attr_values = analyzer.feature_attr(
        model,
        args.attr_method,
        valid_X,
        valid_y,
        num_classes,
        device=device,
        input_batch_size=args.input_batch_size,
        baseline_batch_size=args.baseline_batch_size,
    )
    print("shape of attr_values:", attr_values.shape)
    np.savez(output_file, attr_values=attr_values)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
