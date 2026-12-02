"""External baseline models: direct training + evaluation at fixed checkpoints."""
from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from mywf.data import (
    PACKET_CHECKPOINTS,
)
from mywf.features import dir_sequence_at_checkpoint
from mywf.replay import _classification_metrics
from mywf.utils import (
    DEFAULT_SEED,
    atomic_output_directory,
    collect_environment,
    seed_everything,
    write_json,
)


# ---------------------------------------------------------------------------
# Baseline configs
# ---------------------------------------------------------------------------

BASELINE_CONFIGS = {
    "AWF":   {"max_len": 3000, "batch": 256, "lr": 0.0008, "opt": "RMSprop",   "wd": 0.0},
    "DF":    {"max_len": 5000, "batch": 128, "lr": 0.0020, "opt": "Adamax",    "wd": 0.0},
    "BAPM":  {"max_len": 8500, "batch": 128, "lr": 0.0005, "opt": "Adam",      "wd": 0.0},
    "TF":    {"max_len": 5000, "batch": 512, "lr": 0.0001, "opt": "Adam",      "wd": 0.0},
    "TMWF":  {"max_len": 30720, "batch": 80,  "lr": 0.0005, "opt": "Adam",     "wd": 0.0},
    "NetCLR":{"max_len": 5000, "batch": 256, "lr": 0.0003, "opt": "Adam",      "wd": 0.0},
}

# TF is a feature extractor (output 64-dim), needs kNN
# NetCLR outputs logits directly


# ---------------------------------------------------------------------------
# Dataset for baselines: DIR sequences at a specific checkpoint
# ---------------------------------------------------------------------------

class DirDataset(torch.utils.data.Dataset):
    """Yields DIR sequences [1, max_len] for a specific packet checkpoint."""

    def __init__(self, X: np.ndarray, y: np.ndarray, indices: np.ndarray,
                 checkpoint: int, max_len: int):
        self.X = X
        self.y = y
        self.indices = np.asarray(indices, dtype=np.int64)
        self.checkpoint = checkpoint
        self.max_len = max_len

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, pos: int):
        idx = int(self.indices[pos])
        seq = dir_sequence_at_checkpoint(self.X[idx], self.checkpoint, self.max_len)
        return (
            torch.from_numpy(seq).unsqueeze(0),  # [1, max_len]
            torch.tensor(int(self.y[idx]), dtype=torch.long),
        )


def _make_dir_loader(dataset, batch_size, shuffle, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        generator=g, pin_memory=torch.cuda.is_available(),
    )


# ---------------------------------------------------------------------------
# Cyclic fixed-checkpoint training dataset
# ---------------------------------------------------------------------------

CYCLIC_FIXED_CHECKPOINT_REGIME = "cyclic_fixed_checkpoints"


def fixed_checkpoint_sampling_contract(max_len: int) -> dict[str, object]:
    """Return the auditable cyclic fixed-checkpoint protocol."""
    return {
        "distribution": "cyclic_fixed_checkpoints",
        "checkpoints": list(PACKET_CHECKPOINTS),
        "assignment": "(sample_position + epoch) mod checkpoint_count",
        "cycle_length_epochs": len(PACKET_CHECKPOINTS),
        "max_packets": min(int(max_len), int(PACKET_CHECKPOINTS[-1])),
        "validation": "full_flow",
        "truncation": "flow_end_and_model_max_len",
    }


def build_baseline_training_contract(
    model_name: str,
    *,
    epochs: int,
    seed: int,
    train_samples: int,
    model_val_samples: int,
) -> dict[str, object]:
    """Describe the exact optimization budget and prefix exposure protocol."""
    cfg = BASELINE_CONFIGS[model_name]
    sampling = fixed_checkpoint_sampling_contract(int(cfg["max_len"]))
    exposure = {
        "per_sample_per_epoch": 1,
        "total_per_sample": int(epochs),
        "cycle_length_epochs": int(sampling["cycle_length_epochs"]),
        "assignment": str(sampling["assignment"]),
        "truncation": str(sampling["truncation"]),
    }
    return {
        "model_name": model_name,
        "seed": int(seed),
        "epochs": int(epochs),
        "train_samples": int(train_samples),
        "model_val_samples": int(model_val_samples),
        "batch_size": int(cfg["batch"]),
        "optimizer": str(cfg["opt"]),
        "learning_rate": float(cfg["lr"]),
        "weight_decay": float(cfg["wd"]),
        "max_len": int(cfg["max_len"]),
        "training_regime": CYCLIC_FIXED_CHECKPOINT_REGIME,
        "prefix_exposure": exposure,
        "model_val_input": "full_flow_truncated_to_model_max_len",
    }


class CyclicFixedCheckpointDirDataset(torch.utils.data.Dataset):
    """Cycle each training flow through the fixed packet checkpoints."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        indices: np.ndarray,
        max_len: int,
    ):
        self.X = X
        self.y = y
        self.indices = np.asarray(indices, dtype=np.int64)
        self.max_len = int(max_len)
        self._epoch = 0
        if self.max_len <= 0:
            raise ValueError("max_len must be positive")

    def set_epoch(self, epoch: int):
        self._epoch = int(epoch)

    def __len__(self):
        return len(self.indices)

    def checkpoint(self, pos: int) -> int:
        selected = (int(pos) + self._epoch) % len(PACKET_CHECKPOINTS)
        return int(PACKET_CHECKPOINTS[selected])

    def __getitem__(self, pos: int):
        idx = int(self.indices[pos])
        sequence = dir_sequence_at_checkpoint(
            self.X[idx], self.checkpoint(pos), self.max_len
        )
        return (
            torch.from_numpy(sequence).unsqueeze(0),
            torch.tensor(int(self.y[idx]), dtype=torch.long),
        )


def make_baseline_training_datasets(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    max_len: int,
) -> tuple[torch.utils.data.Dataset, torch.utils.data.Dataset]:
    """Build the shared fixed-checkpoint training and FlowEnd validation datasets."""
    return (
        CyclicFixedCheckpointDirDataset(
            X,
            y,
            train_idx,
            max_len,
        ),
        DirDataset(
            X, y, val_idx, PACKET_CHECKPOINTS[-1], max_len
        ),
    )


def validate_baseline_training_regime(
    checkpoint: Mapping[str, object],
    expected: str,
) -> str:
    """Reject checkpoints produced under a different prefix protocol."""
    model_config = checkpoint.get("model_config")
    if not isinstance(model_config, Mapping):
        raise ValueError("baseline checkpoint is missing model_config")
    actual = model_config.get("training_regime")
    if actual != expected:
        raise ValueError(
            "baseline training regime mismatch: "
            f"expected {expected!r}, got {actual!r}"
        )
    return str(actual)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_baseline(
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    output_dir: str | Path,
    device: str | torch.device = "auto",
    epochs: int = 15,
    seed: int = DEFAULT_SEED,
) -> Path:
    """Train a conventional classifier on the paper checkpoint schedule."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output exists: {output_dir}")

    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else device)
    cfg = BASELINE_CONFIGS[model_name]
    seed_everything(seed)

    num_classes = len(np.unique(y))
    max_len = cfg["max_len"]

    # Import baseline models
    sys.path.insert(0, str(Path(__file__).parent.parent / "baseline"))
    from AWF import AWF
    from DF import DF
    from BAPM import BAPM
    from TF import TF
    from TMWF import TMWF
    from NetCLR import NetCLR
    model_map = {"AWF": AWF, "DF": DF, "BAPM": BAPM, "TF": TF, "TMWF": TMWF, "NetCLR": NetCLR}
    model = model_map[model_name](num_classes).to(dev)
    # TF is a feature extractor (64-dim), not a classifier; add a linear head
    if model_name == "TF":
        model = torch.nn.Sequential(model, torch.nn.Linear(64, num_classes).to(dev))

    train_ds, val_ds = make_baseline_training_datasets(
        X,
        y,
        train_idx,
        val_idx,
        max_len,
    )

    train_loader = _make_dir_loader(train_ds, cfg["batch"], True, seed)
    val_loader = _make_dir_loader(val_ds, cfg["batch"], False, seed)

    optimizer = getattr(torch.optim, cfg["opt"])(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"],
    )
    criterion = torch.nn.CrossEntropyLoss()

    best_acc = -1.0
    best_state = None
    best_epoch = 0
    history = []
    training_contract = build_baseline_training_contract(
        model_name,
        epochs=epochs,
        seed=seed,
        train_samples=len(train_idx),
        model_val_samples=len(val_idx),
    )

    for epoch in tqdm(range(epochs), desc=f"Training {model_name}", unit="epoch", dynamic_ncols=True):
        train_ds.set_epoch(epoch)
        model.train()
        total_loss = 0.0
        n = 0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(dev), y_batch.to(dev)
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y_batch)
            n += len(y_batch)

        # Validate
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(dev), y_batch.to(dev)
                logits = model(x_batch)
                val_correct += (logits.argmax(1) == y_batch).sum().item()
                val_total += len(y_batch)
        val_acc = val_correct / val_total

        history.append({"epoch": epoch, "train_loss": total_loss / n, "val_acc": val_acc})

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

    # Save
    with atomic_output_directory(output_dir) as staging:
        torch.save({
            "model_state_dict": best_state,
            "epoch": best_epoch,
            "val_acc": best_acc,
            "model_config": {
                "num_classes": num_classes,
                "max_len": max_len,
                "seed": int(seed),
                "training_regime": CYCLIC_FIXED_CHECKPOINT_REGIME,
                "prefix_sampling": fixed_checkpoint_sampling_contract(max_len),
            },
        }, staging / "best_model.pt")
        with (staging / "history.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        write_json(staging / "training_contract.json", training_contract)
        write_json(staging / "environment.json", collect_environment())
        write_json(staging / "run_state.json", {"status": "complete"})

    return output_dir


# ---------------------------------------------------------------------------
# Evaluation at fixed checkpoints
# ---------------------------------------------------------------------------

def eval_baseline_at_checkpoints(
    model_name: str,
    model_path: str | Path,
    X: np.ndarray,
    y: np.ndarray,
    test_idx: np.ndarray,
    device: str | torch.device = "auto",
    metrics_fn: Callable[
        [np.ndarray, np.ndarray], Mapping[str, float]
    ] | None = None,
    expected_training_regime: str = CYCLIC_FIXED_CHECKPOINT_REGIME,
) -> dict[int, dict[str, float]]:
    """Evaluate trained baseline at all 9 fixed checkpoints. Returns {cp: metrics}."""
    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else device)
    cfg = BASELINE_CONFIGS[model_name]
    max_len = cfg["max_len"]

    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    validate_baseline_training_regime(
        ckpt, expected=expected_training_regime
    )
    num_classes = ckpt["model_config"]["num_classes"]

    sys.path.insert(0, str(Path(__file__).parent.parent / "baseline"))
    from AWF import AWF
    from DF import DF
    from BAPM import BAPM
    from TF import TF
    from TMWF import TMWF
    from NetCLR import NetCLR
    model_map = {"AWF": AWF, "DF": DF, "BAPM": BAPM, "TF": TF, "TMWF": TMWF, "NetCLR": NetCLR}
    model = model_map[model_name](num_classes).to(dev)
    # TF is a feature extractor; add classification head for direct evaluation
    if model_name == "TF":
        model = torch.nn.Sequential(model, torch.nn.Linear(64, num_classes).to(dev))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    calculate_metrics = metrics_fn or _classification_metrics
    results = {}
    for cp in tqdm(PACKET_CHECKPOINTS, desc=f"Eval {model_name}", unit="cp", dynamic_ncols=True):
        ds = DirDataset(X, y, test_idx, cp, max_len)
        loader = _make_dir_loader(
            ds,
            cfg["batch"],
            False,
            int(ckpt["model_config"].get("seed", DEFAULT_SEED)),
        )

        all_preds = []
        all_labels = []
        with torch.no_grad():
            for x_batch, y_batch in loader:
                x_batch = x_batch.to(dev)
                logits = model(x_batch)
                all_preds.append(logits.argmax(1).cpu().numpy())
                all_labels.append(y_batch.numpy())

        preds = np.concatenate(all_preds)
        labels = np.concatenate(all_labels)
        results[int(cp)] = dict(calculate_metrics(labels, preds))

    return results
