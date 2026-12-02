"""Training loop, model selection, threshold calibration for early-stop model."""
from __future__ import annotations

import csv
from functools import partial
import json
import math
import shutil
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score
from tqdm import tqdm

from mywf.data import (
    COST_NORMALIZER, CHECKPOINT_COUNT, FlowSplits, NormalizationStats,
    compute_normalization, load_cw_data, load_splits,
)
from mywf.features import build_flow_features, feature_spec
from mywf.model import StreamingModel, masked_forward
from mywf.loss import compute_loss, first_stop_distribution
from mywf.utils import (
    DEFAULT_SEED, atomic_file, atomic_output_directory, write_json,
    canonical_json_sha256, seed_everything, seed_worker, collect_environment,
)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class OnlineDataset(torch.utils.data.Dataset):
    """Build WTCM features on demand rather than caching the full dataset."""

    def __init__(self, X: np.ndarray, y: np.ndarray, indices: np.ndarray,
                 stats: NormalizationStats):
        self.X = X
        self.y = y
        self.indices = np.asarray(indices, dtype=np.int64)
        self.stats = stats
        spec = feature_spec(X)
        if stats.taf_mean.shape != (spec['input_channels'],) or stats.taf_std.shape != stats.taf_mean.shape:
            raise ValueError('Normalization channels do not match source representation')

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, pos: int):
        feat = build_flow_features(self.X[int(self.indices[pos])])
        wtcm = feat.matrix.copy()
        aux = feat.auxiliary.copy()
        mask = feat.valid_mask.copy()
        obs = feat.observed_packets.copy()
        flow_end = feat.flow_end.copy()

        # Normalize
        wtcm = (wtcm - self.stats.taf_mean[None, :, None]) / self.stats.taf_std[None, :, None]
        aux = (aux - self.stats.aux_mean[None, :]) / self.stats.aux_std[None, :]
        wtcm[~mask] = 0.0
        aux[~mask] = 0.0

        return {
            "wtcm": torch.from_numpy(wtcm.astype(np.float32)),
            "auxiliary": torch.from_numpy(aux.astype(np.float32)),
            "valid_mask": torch.from_numpy(mask),
            "observed_packets": torch.from_numpy(obs),
            "flow_end": torch.from_numpy(flow_end),
            "label": torch.tensor(int(self.y[int(self.indices[pos])]), dtype=torch.long),
            "row_id": torch.tensor(int(self.indices[pos]), dtype=torch.long),
        }


def make_loader(dataset: OnlineDataset, batch_size: int, shuffle: bool,
                num_workers: int, seed: int) -> torch.utils.data.DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers,
        worker_init_fn=partial(seed_worker, seed=seed),
        generator=g, pin_memory=torch.cuda.is_available(),
    )


# ---------------------------------------------------------------------------
# Training one epoch
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: StreamingModel,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler,
    device: torch.device,
    alpha_aux: float,
    lambda_early: float,
    expected_ce_weight: float,
    grad_clip: float,
) -> dict[str, float]:
    model.train()
    totals = {"total": 0.0, "expected_ce": 0.0, "auxiliary_ce": 0.0, "expected_cost": 0.0}
    n = 0
    amp = device.type == "cuda"
    for batch in tqdm(loader, desc="Training", unit="batch", leave=False, dynamic_ncols=True):
        wtcm = batch["wtcm"].to(device, non_blocking=True)
        aux = batch["auxiliary"].to(device, non_blocking=True)
        mask = batch["valid_mask"].to(device, non_blocking=True)
        obs = batch["observed_packets"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            out = masked_forward(model, wtcm, aux, mask)
            loss = compute_loss(
                out.logits, out.stop_logits, labels, mask, obs,
                float(COST_NORMALIZER), alpha_aux, lambda_early, expected_ce_weight,
            )
        scaler.scale(loss.total).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        bs = len(labels)
        n += bs
        for k in totals:
            totals[k] += float(getattr(loss, k).detach()) * bs
    return {k: v / n for k, v in totals.items()}


# ---------------------------------------------------------------------------
# Collect outputs (logits, stop scores)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CollectedOutputs:
    logits: np.ndarray        # [N, T, K]
    stop_scores: np.ndarray   # [N, T]
    states: np.ndarray        # [N, T, H]
    labels: np.ndarray        # [N]
    row_ids: np.ndarray       # [N]
    valid_mask: np.ndarray    # [N, T]
    observed_packets: np.ndarray  # [N, T]


def collect_outputs(model: StreamingModel, loader, device: torch.device) -> CollectedOutputs:
    model.eval()
    parts = {"logits": [], "stop_scores": [], "states": [], "labels": [],
             "row_ids": [], "valid_mask": [], "observed_packets": []}
    with torch.no_grad():
        for batch in loader:
            wtcm = batch["wtcm"].to(device, non_blocking=True)
            aux = batch["auxiliary"].to(device, non_blocking=True)
            mask = batch["valid_mask"].to(device, non_blocking=True)
            out = masked_forward(model, wtcm, aux, mask)
            parts["logits"].append(out.logits.float().cpu().numpy())
            parts["stop_scores"].append(torch.sigmoid(out.stop_logits).float().cpu().numpy())
            st = out.states.float().cpu().numpy()
            st[~batch["valid_mask"].numpy()] = 0.0
            parts["states"].append(st)
            parts["labels"].append(batch["label"].numpy())
            parts["row_ids"].append(batch["row_id"].numpy())
            parts["valid_mask"].append(batch["valid_mask"].numpy())
            parts["observed_packets"].append(batch["observed_packets"].numpy())
    return CollectedOutputs(
        logits=np.concatenate(parts["logits"]),
        stop_scores=np.concatenate(parts["stop_scores"]),
        states=np.concatenate(parts["states"]).astype(np.float32, copy=False),
        labels=np.concatenate(parts["labels"]).astype(np.int64, copy=False),
        row_ids=np.concatenate(parts["row_ids"]).astype(np.int64, copy=False),
        valid_mask=np.concatenate(parts["valid_mask"]).astype(np.bool_, copy=False),
        observed_packets=np.concatenate(parts["observed_packets"]).astype(np.int64, copy=False),
    )


# ---------------------------------------------------------------------------
# Model selection metrics
# ---------------------------------------------------------------------------

def _expected_packets(outputs: CollectedOutputs) -> float:
    clipped = np.clip(outputs.stop_scores, 1e-7, 1 - 1e-7)
    logits = np.log(clipped) - np.log1p(-clipped)
    probs = first_stop_distribution(
        torch.from_numpy(logits), torch.from_numpy(outputs.valid_mask)
    ).numpy()
    return float((probs * outputs.observed_packets).sum(axis=1).mean())


def _flow_end_metrics(outputs: CollectedOutputs):
    final_idx = outputs.valid_mask.sum(axis=1) - 1
    preds = outputs.logits[np.arange(len(outputs.labels)), final_idx].argmax(axis=1)
    acc = float(np.mean(preds == outputs.labels))
    f1 = float(f1_score(outputs.labels, preds, average="macro", zero_division=0))
    return acc, f1


# ---------------------------------------------------------------------------
# Threshold candidates
# ---------------------------------------------------------------------------

def make_threshold_candidates(
    stop_scores: np.ndarray, valid_mask: np.ndarray, max_candidates: int = 101
) -> tuple[float, ...]:
    """Generate candidate thresholds from non-final valid-step scores."""
    non_final = valid_mask.copy()
    last_idx = valid_mask.sum(axis=1) - 1
    non_final[np.arange(len(valid_mask)), last_idx] = False
    active = stop_scores[non_final]
    if len(active) == 0:
        return ()
    q = np.linspace(0.0, 1.0, min(max_candidates, len(active)))
    values = np.quantile(active, q)
    return tuple(float(v) for v in np.unique(values))


# ---------------------------------------------------------------------------
# Risk calibration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CalibrationResult:
    threshold: float | None  # None means full_flow_only
    accuracy: float
    mean_packets: float
    risk_ucb: float
    rows: list[dict[str, Any]]


def empirical_bernstein_ucb(deltas: np.ndarray, candidate_count: int, alpha: float) -> float:
    """Empirical Bernstein upper confidence bound for mean of deltas in [-1,1]."""
    n = len(deltas)
    transformed = (deltas + 1.0) / 2.0
    var = transformed.var(ddof=1)
    log_term = np.log(2.0 * candidate_count / alpha)
    upper = min(1.0,
                transformed.mean()
                + np.sqrt(2.0 * var * log_term / n)
                + 7.0 * log_term / (3.0 * (n - 1)))
    return float(2.0 * upper - 1.0)


def _apply_policy_fast(
    logits: np.ndarray, stop_scores: np.ndarray,
    valid_mask: np.ndarray, observed_packets: np.ndarray,
    threshold: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply stop policy: return (predictions, stop_indices, used_packets)."""
    N, T = valid_mask.shape
    last_idx = valid_mask.sum(axis=1) - 1
    stop_idx = last_idx.copy()
    reasons = np.full(N, "flow_end")

    if threshold is not None:
        non_final = valid_mask.copy()
        non_final[np.arange(N), last_idx] = False
        crossings = (stop_scores >= threshold) & non_final
        has = crossings.any(axis=1)
        stop_idx[has] = crossings.argmax(axis=1)[has]
        reasons[has] = "threshold"

    preds = logits[np.arange(N), stop_idx].argmax(axis=1).astype(np.int64)
    pkts = observed_packets[np.arange(N), stop_idx].astype(np.int64, copy=True)
    return preds, stop_idx, pkts


def calibrate_policy(
    outputs: CollectedOutputs,
    candidates: tuple[float, ...],
    max_accuracy_drop: float,
    confidence: float,
) -> CalibrationResult:
    """Select threshold with risk-controlled accuracy drop."""
    labels = outputs.labels
    # Baseline: full_flow_only
    base_preds, _, base_pkts = _apply_policy_fast(
        outputs.logits, outputs.stop_scores, outputs.valid_mask,
        outputs.observed_packets, None,
    )
    base_err = (base_preds != labels).astype(np.float64)
    alpha = 1.0 - confidence
    candidate_count = len(candidates) + 1  # +1 for fallback

    rows = []
    best = None  # (threshold, mean_packets, accuracy, risk_ucb)

    for ci, thresh in enumerate(candidates):
        preds, _, pkts = _apply_policy_fast(
            outputs.logits, outputs.stop_scores, outputs.valid_mask,
            outputs.observed_packets, thresh,
        )
        dyn_err = (preds != labels).astype(np.float64)
        deltas = dyn_err - base_err
        ucb = empirical_bernstein_ucb(deltas, candidate_count, alpha)
        acc = float(1.0 - dyn_err.mean())
        mpkts = float(pkts.mean())
        eligible = ucb <= max_accuracy_drop
        rows.append({
            "candidate_index": ci, "mode": "threshold", "threshold": thresh,
            "accuracy": acc, "mean_observed_packets": mpkts,
            "mean_error_delta": float(deltas.mean()),
            "risk_ucb": ucb, "eligible": eligible,
        })
        if eligible:
            if best is None or (mpkts, -acc, -thresh, ci) < (best[1], -best[2], -(best[0] or math.inf), ci):
                best = (thresh, mpkts, acc, ucb)

    # Fallback row
    fallback_acc = float(1.0 - base_err.mean())
    fallback_pkts = float(base_pkts.mean())
    rows.append({
        "candidate_index": len(candidates), "mode": "full_flow_only",
        "threshold": None, "accuracy": fallback_acc,
        "mean_observed_packets": fallback_pkts,
        "mean_error_delta": 0.0, "risk_ucb": 0.0, "eligible": True,
    })

    if best is None:
        # Fallback
        return CalibrationResult(
            threshold=None, accuracy=fallback_acc,
            mean_packets=fallback_pkts, risk_ucb=0.0, rows=rows,
        )
    return CalibrationResult(
        threshold=best[0], accuracy=best[2],
        mean_packets=best[1], risk_ucb=best[3], rows=rows,
    )


# ---------------------------------------------------------------------------
# Full training + calibration pipeline
# ---------------------------------------------------------------------------

def train_and_calibrate(
    config: dict[str, Any],
    output_dir: str | Path,
    device: str | torch.device,
    *,
    data: tuple[np.ndarray, np.ndarray] | None = None,
    splits: FlowSplits | None = None,
) -> Path:
    """Complete train → model_val selection → calibration."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output exists: {output_dir}")

    dev = torch.device(device)
    seed = config.get("seed", DEFAULT_SEED)
    seed_everything(seed)

    # Load data
    source = Path(config["source_path"])
    X, y = load_cw_data(source) if data is None else data
    config = {**config, **feature_spec(X, expected=config.get('feature_type'))}
    num_classes = config.get("num_classes", 95)

    # Split
    from mywf.data import splits_for_source, save_splits
    if splits is None:
        splits = splits_for_source(source, y, seed)
    split_fp = splits.fingerprint()

    # Normalization (train only)
    norm = compute_normalization(X, splits.train_idx, split_fp)

    # Datasets
    train_ds = OnlineDataset(X, y, splits.train_idx, norm)
    val_ds = OnlineDataset(X, y, splits.model_val_idx, norm)
    cal_ds = OnlineDataset(X, y, splits.calibration_idx, norm)

    batch_size = config.get("batch_size", 128)
    num_workers = config.get("num_workers", 4)
    train_loader = make_loader(train_ds, batch_size, True, num_workers, seed)
    val_loader = make_loader(val_ds, batch_size, False, num_workers, seed)
    cal_loader = make_loader(cal_ds, batch_size, False, num_workers, seed)

    # Model
    model = StreamingModel(
        num_classes=num_classes,
        input_channels=len(norm.taf_mean),
        hidden_size=config.get("hidden_size", 256),
        dropout=config.get("dropout", 0.2),
        stop_input_mode=config.get("stop_input_mode", "hidden_uncertainty"),
    ).to(dev)

    lr = config.get("learning_rate", 3e-4)
    wd = config.get("weight_decay", 1e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))
    except AttributeError:
        scaler = torch.cuda.amp.GradScaler(enabled=(dev.type == "cuda"))

    epochs = config.get("epochs", 15)
    patience = config.get("patience", 8)
    grad_clip = config.get("grad_clip", 1.0)
    alpha_aux = config.get("alpha_aux", 0.5)
    lambda_early = config.get("lambda_early", 0.5)
    expected_ce_weight = config.get("expected_ce_weight", 1.0)

    best_checkpoint = None
    best_metrics = None  # (macro_f1, accuracy, expected_pkts, epoch)
    patience_counter = 0
    log_rows = []

    with atomic_output_directory(output_dir) as staging:
        # Save config
        write_json(staging / "config.json", config)
        write_json(staging / "environment.json", collect_environment())
        norm.save(staging / "normalization.npz")
        save_splits(staging / "splits.npz", splits)

        for epoch in tqdm(range(epochs), desc="Training", unit="epoch"):
            losses = train_one_epoch(model, train_loader, optimizer, scaler, dev,
                                     alpha_aux, lambda_early, expected_ce_weight, grad_clip)
            val_out = collect_outputs(model, val_loader, dev)
            val_acc, val_f1 = _flow_end_metrics(val_out)
            val_ep = _expected_packets(val_out)

            is_better = (best_metrics is None or
                         (val_f1, val_acc, -val_ep, -epoch) > (best_metrics[0], best_metrics[1], -best_metrics[2], -best_metrics[3]))
            if is_better:
                best_metrics = (val_f1, val_acc, val_ep, epoch)
                best_checkpoint = {
                    "model_state_dict": {k: v.cpu().clone() for k, v in model.state_dict().items()},
                    "epoch": epoch,
                }
                patience_counter = 0
            else:
                patience_counter += 1

            log_rows.append({
                "epoch": epoch, **losses,
                "val_accuracy": val_acc, "val_macro_f1": val_f1,
                "val_expected_packets": val_ep,
            })

            if patience_counter >= patience:
                break

        if best_checkpoint is None:
            raise RuntimeError("No checkpoint produced")

        # Load best model
        model.load_state_dict(best_checkpoint["model_state_dict"])
        model.to(dev)

        # Generate candidates from model_val
        val_out = collect_outputs(model, val_loader, dev)
        candidates = make_threshold_candidates(
            val_out.stop_scores, val_out.valid_mask,
            config.get("max_candidates", 101),
        )

        # Calibrate
        cal_out = collect_outputs(model, cal_loader, dev)
        cal_result = calibrate_policy(
            cal_out, candidates,
            config.get("max_accuracy_drop", 0.05),
            config.get("confidence", 0.95),
        )

        # Save artifacts
        torch.save(best_checkpoint, staging / "best_model.pt")
        torch.save({
            "model_state_dict": {k: v.cpu().clone() for k, v in model.state_dict().items()},
            "epoch": epoch,
        }, staging / "last_checkpoint.pt")

        # Model val metrics
        write_json(staging / "model_val_metrics.json", {
            "epoch": best_metrics[3],
            "flow_end_macro_f1": best_metrics[0],
            "flow_end_accuracy": best_metrics[1],
            "expected_packets": best_metrics[2],
            "candidate_count": len(candidates),
            "threshold_candidates": list(candidates),
        })

        # Risk calibration CSV
        with (staging / "risk_calibration.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "candidate_index", "mode", "threshold", "accuracy",
                "mean_observed_packets", "mean_error_delta", "risk_ucb", "eligible",
            ])
            w.writeheader()
            w.writerows(cal_result.rows)

        # Stop policy
        policy = {
            "mode": "threshold" if cal_result.threshold is not None else "full_flow_only",
            "threshold": cal_result.threshold,
            "max_accuracy_drop": config.get("max_accuracy_drop", 0.05),
            "confidence": config.get("confidence", 0.95),
        }
        write_json(staging / "stop_policy.json", policy)

        # Training log
        with (staging / "train_log.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "epoch", "total", "expected_ce", "auxiliary_ce", "expected_cost",
                "val_accuracy", "val_macro_f1", "val_expected_packets",
            ])
            w.writeheader()
            for row in log_rows:
                w.writerow({k: row[k] for k in w.fieldnames})

        # Data contract
        write_json(staging / "data_contract.json", {
            "source_path": str(source.resolve()),
            "num_classes": num_classes,
            "seed": seed,
            "split_fingerprint": split_fp,
            "normalization_fingerprint": norm.digest(),
            "test_rows_consumed": False,
        })

        write_json(staging / "run_state.json", {"status": "complete"})

    return output_dir


def recalibrate_run(
    base_run: str | Path,
    output_dir: str | Path,
    max_accuracy_drop: float,
    device: str | torch.device,
    batch_size: int = 128,
    num_workers: int = 4,
) -> Path:
    """Reuse a frozen model and change only its calibration risk budget."""
    base_run = Path(base_run)
    output_dir = Path(output_dir)
    if not base_run.is_dir():
        raise FileNotFoundError(base_run)
    required = (
        "config.json",
        "best_model.pt",
        "normalization.npz",
        "splits.npz",
        "model_val_metrics.json",
    )
    missing = [name for name in required if not (base_run / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"base run is missing required artifacts: {', '.join(missing)}"
        )
    if output_dir.exists():
        raise FileExistsError(f"Output exists: {output_dir}")
    if not 0.0 <= max_accuracy_drop <= 1.0:
        raise ValueError("max_accuracy_drop must be in [0, 1]")

    dev = torch.device(device)
    config = json.loads((base_run / "config.json").read_text(encoding="utf-8"))
    config["max_accuracy_drop"] = float(max_accuracy_drop)
    seed = int(config.get("seed", DEFAULT_SEED))
    seed_everything(seed)

    source = Path(config["source_path"])
    if not source.is_file():
        contract_path = base_run / "data_contract.json"
        if contract_path.is_file():
            contract_source = Path(
                json.loads(contract_path.read_text(encoding="utf-8"))["source_path"]
            )
            if contract_source.is_file():
                source = contract_source
    X, y = load_cw_data(source)
    splits = load_splits(base_run / "splits.npz", y)
    norm = NormalizationStats.load(base_run / "normalization.npz")
    calibration_dataset = OnlineDataset(X, y, splits.calibration_idx, norm)
    calibration_loader = make_loader(
        calibration_dataset,
        batch_size,
        False,
        num_workers,
        seed,
    )

    model = StreamingModel(
        num_classes=int(config["num_classes"]),
        input_channels=len(norm.taf_mean),
        hidden_size=int(config.get("hidden_size", 256)),
        dropout=float(config.get("dropout", 0.2)),
        stop_input_mode=config.get("stop_input_mode", "hidden_uncertainty"),
    ).to(dev)
    checkpoint = torch.load(
        base_run / "best_model.pt",
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    model_val = json.loads(
        (base_run / "model_val_metrics.json").read_text(encoding="utf-8")
    )
    candidates = tuple(float(value) for value in model_val["threshold_candidates"])
    outputs = collect_outputs(model, calibration_loader, dev)
    calibration = calibrate_policy(
        outputs,
        candidates,
        float(max_accuracy_drop),
        float(config.get("confidence", 0.95)),
    )

    with atomic_output_directory(output_dir) as staging:
        for name in (
            "best_model.pt",
            "normalization.npz",
            "splits.npz",
            "model_val_metrics.json",
        ):
            shutil.copy2(base_run / name, staging / name)
        write_json(staging / "config.json", config)
        write_json(staging / "environment.json", collect_environment())

        with (staging / "risk_calibration.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=(
                    "candidate_index",
                    "mode",
                    "threshold",
                    "accuracy",
                    "mean_observed_packets",
                    "mean_error_delta",
                    "risk_ucb",
                    "eligible",
                ),
            )
            writer.writeheader()
            writer.writerows(calibration.rows)

        write_json(
            staging / "stop_policy.json",
            {
                "mode": (
                    "threshold"
                    if calibration.threshold is not None
                    else "full_flow_only"
                ),
                "threshold": calibration.threshold,
                "max_accuracy_drop": float(max_accuracy_drop),
                "confidence": float(config.get("confidence", 0.95)),
            },
        )
        original_contract = {}
        if (base_run / "data_contract.json").is_file():
            original_contract = json.loads(
                (base_run / "data_contract.json").read_text(encoding="utf-8")
            )
        original_contract.update(
            {
                "source_path": str(source.resolve()),
                "derived_from_run": str(base_run.resolve()),
                "test_rows_consumed": False,
            }
        )
        write_json(staging / "data_contract.json", original_contract)
        write_json(
            staging / "recalibration.json",
            {
                "base_run": str(base_run.resolve()),
                "max_accuracy_drop": float(max_accuracy_drop),
                "calibration_samples": int(len(splits.calibration_idx)),
            },
        )
        write_json(staging / "run_state.json", {"status": "complete"})
    return output_dir
