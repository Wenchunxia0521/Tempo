import argparse
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch

from WFlib import models
from WFlib.tools import data_processor
from WFlib.tools.spatial_utils import compute_spatial_distribution


FIX_SEED = 2026


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Spatial analysis")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--valid_file", type=str, default="valid")
    parser.add_argument("--feature", type=str, default="DIR")
    parser.add_argument("--seq_len", type=int, default=5000)
    parser.add_argument("--num_workers", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--checkpoints", type=str, default="./checkpoints/")
    parser.add_argument("--save_name", type=str, default="base")
    parser.add_argument("--seed", type=int, default=FIX_SEED)
    return parser.parse_args(argv)


def _save_spatial_atomic(output_path, centroids, radii):
    descriptor, temporary_path = tempfile.mkstemp(
        prefix=f"{output_path.name}.",
        suffix=".tmp.npz",
        dir=output_path.parent,
    )
    os.close(descriptor)
    try:
        np.savez(
            temporary_path,
            centroid=centroids,
            radius=radii,
        )
        os.replace(temporary_path, output_path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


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
    if not input_dir.exists():
        raise FileNotFoundError(
            f"The dataset path does not exist: {input_dir}"
        )
    checkpoint_dir = Path(args.checkpoints) / args.dataset / args.model
    output_path = checkpoint_dir / "spatial_distribution.npz"
    if output_path.exists():
        print(f"{output_path} has been generated.")
        return 0

    valid_path = input_dir / f"{args.valid_file}.npz"
    loader = data_processor.load_file_iter(
        valid_path,
        args.feature,
        args.seq_len,
        args.batch_size,
        is_train=False,
        num_workers=args.num_workers,
    )
    try:
        num_classes = loader.dataset.num_classes
        sample_shape = tuple(loader.dataset[0][0].shape)
        print(
            f"Valid: X={(len(loader.dataset), *sample_shape)}, "
            f"y={loader.dataset.y_shape}"
        )
        print(f"num_classes: {num_classes}")

        model = getattr(models, args.model)(num_classes)
        model.load_state_dict(
            torch.load(
                checkpoint_dir / f"{args.save_name}.pth",
                map_location="cpu",
            )
        )
        model.to(device)
        centroids, radii = compute_spatial_distribution(
            model,
            loader,
            num_classes,
            device,
            scratch_dir=checkpoint_dir,
        )
        _save_spatial_atomic(output_path, centroids, radii)
    finally:
        loader.dataset.close()
    print(f"Generate {output_path} done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
