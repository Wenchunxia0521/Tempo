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
    parser.add_argument("--train_file", type=str, default="train")
    parser.add_argument("--valid_file", type=str, default="valid")
    parser.add_argument("--feature", type=str, default="DIR")
    parser.add_argument("--seq_len", type=int, default=5000)
    parser.add_argument("--num_workers", type=int, default=10)
    parser.add_argument("--train_epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=2e-3)
    parser.add_argument("--optimizer", type=str, default="Adam")
    parser.add_argument("--loss", type=str, default="CrossEntropyLoss")
    parser.add_argument("--lradj", type=str, default="None")
    parser.add_argument(
        "--eval_metrics",
        nargs="+",
        required=True,
        type=str,
    )
    parser.add_argument("--save_metric", type=str, default="F1-score")
    parser.add_argument("--checkpoints", type=str, default="./checkpoints/")
    parser.add_argument("--load_file", type=str, default=None)
    parser.add_argument("--save_name", type=str, default="base")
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
    checkpoint_dir = Path(args.checkpoints) / args.dataset / args.model
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_file = checkpoint_dir / f"{args.save_name}.pth"
    if output_file.exists():
        print(f"{output_file} has been generated.")
        return 1

    train_path = input_dir / f"{args.train_file}.npz"
    valid_path = input_dir / f"{args.valid_file}.npz"
    print(f"loading train file: {train_path}")
    train_iter = data_processor.load_file_iter(
        train_path,
        args.feature,
        args.seq_len,
        args.batch_size,
        is_train=True,
        num_workers=args.num_workers,
        num_tabs=args.num_tabs,
    )
    valid_iter = data_processor.load_file_iter(
        valid_path,
        args.feature,
        args.seq_len,
        args.batch_size,
        is_train=False,
        num_workers=args.num_workers,
        num_tabs=args.num_tabs,
    )

    try:
        num_classes = train_iter.dataset.num_classes
        sample_shape = tuple(train_iter.dataset[0][0].shape)
        valid_sample_shape = tuple(valid_iter.dataset[0][0].shape)
        print(
            f"Train: X={(len(train_iter.dataset), *sample_shape)}, "
            f"y={train_iter.dataset.y_shape}"
        )
        print(
            f"Valid: X={(len(valid_iter.dataset), *valid_sample_shape)}, "
            f"y={valid_iter.dataset.y_shape}"
        )
        print(f"num_classes: {num_classes}")

        model = getattr(models, args.model)(num_classes)
        optimizer = getattr(torch.optim, args.optimizer)(
            model.parameters(),
            lr=args.learning_rate,
        )

        if args.load_file is None:
            print("No pre-trained model")
        else:
            print(f"Loading the pretrained model in {args.load_file}")
            checkpoint = torch.load(
                args.load_file,
                map_location=device,
            )
            for key in list(checkpoint):
                if (
                    key.startswith("backbone.")
                    and not key.startswith("backbone.fc")
                ):
                    checkpoint[key[len("backbone."):]] = checkpoint[key]
                del checkpoint[key]
            log = model.load_state_dict(checkpoint, strict=False)
            assert log.missing_keys == ["fc.weight", "fc.bias"]

        model.to(device)
        model_utils.model_train(
            model,
            optimizer,
            train_iter,
            valid_iter,
            args.loss,
            args.save_metric,
            args.eval_metrics,
            args.train_epochs,
            os.fspath(output_file),
            num_classes,
            args.num_tabs,
            device,
            args.lradj,
        )
    finally:
        train_iter.dataset.close()
        valid_iter.dataset.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
