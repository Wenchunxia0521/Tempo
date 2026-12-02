"""Causal stepwise replay and evaluation on test split."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

from mywf.data import (
    CHECKPOINT_COUNT, PACKET_CHECKPOINTS, FlowSplits, NormalizationStats,
    load_cw_data, load_splits,
)
from mywf.model import StreamingModel
from mywf.train import OnlineDataset, make_loader, collect_outputs
from mywf.utils import atomic_output_directory, write_json


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f1),
    }


def _acquisition_metrics(packets: np.ndarray) -> dict[str, float]:
    q = np.quantile(packets.astype(np.float64), [0.25, 0.5, 0.75, 0.9, 0.95])
    return {
        "mean": float(packets.mean()),
        "median": float(np.median(packets)),
        "std": float(packets.std()),
        "p25": float(q[0]), "p50": float(q[1]), "p75": float(q[2]),
        "p90": float(q[3]), "p95": float(q[4]),
    }


def _per_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray, K: int) -> list[dict]:
    rows = []
    for k in range(K):
        m = y_true == k
        s = int(m.sum())
        c = int((y_pred[m] == k).sum())
        rows.append({"class_label": k, "support": s, "correct": c,
                      "accuracy": float(c / s) if s else None})
    return rows


# ---------------------------------------------------------------------------
# Replay one batch
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ReplayOutput:
    fixed_preds: np.ndarray      # [B, T]
    dynamic_preds: np.ndarray    # [B]
    stop_indices: np.ndarray     # [B]
    used_packets: np.ndarray     # [B]
    stop_reasons: np.ndarray     # [B]


def replay_batch(
    model: StreamingModel,
    wtcm: torch.Tensor,
    auxiliary: torch.Tensor,
    valid_mask: torch.Tensor,
    observed_packets: torch.Tensor,
    threshold: float | None,
) -> ReplayOutput:
    """Causal replay: freeze first decision (threshold crossing or flow_end)."""
    B, T = wtcm.shape[:2]
    device = wtcm.device
    state = wtcm.new_zeros((1, B, model.hidden_size))

    fixed_preds = torch.full((B, T), -1, dtype=torch.long, device=device)
    dynamic_preds = torch.full((B,), -1, dtype=torch.long, device=device)
    stop_idx = torch.full((B,), -1, dtype=torch.long, device=device)
    used_pkts = torch.zeros(B, dtype=torch.long, device=device)
    reasons = np.full(B, "", dtype="<U9")

    for t in range(T):
        if t > 0:
            fixed_preds[:, t] = fixed_preds[:, t - 1]
        active = torch.nonzero(valid_mask[:, t], as_tuple=False).flatten()
        if len(active) == 0:
            continue

        out = model.forward_step(
            wtcm[:, t].index_select(0, active),
            auxiliary[:, t].index_select(0, active),
            state.index_select(1, active),
        )
        if state.dtype != out.state.dtype:
            state = state.to(dtype=out.state.dtype)
        state = state.index_copy(1, active, out.state)
        step_pred = out.logits.argmax(dim=1)
        fixed_preds[active, t] = step_pred

        # Dynamic decisions for still-unresolved active rows
        active_unresolved = dynamic_preds.index_select(0, active) < 0
        active_final = (
            torch.ones_like(active_unresolved)
            if t == T - 1
            else ~valid_mask[:, t + 1].index_select(0, active)
        )

        if threshold is not None:
            active_thresh = (
                active_unresolved & ~active_final &
                (torch.sigmoid(out.stop_logit) >= threshold)
            )
            rows = active[active_thresh]
            dynamic_preds[rows] = step_pred[active_thresh]
            stop_idx[rows] = t
            used_pkts[rows] = observed_packets[rows, t]
            reasons[rows.detach().cpu().numpy()] = "threshold"

        # Flow-end fallback
        still_unresolved = dynamic_preds.index_select(0, active) < 0
        end_rows = active[still_unresolved & active_final]
        dynamic_preds[end_rows] = step_pred[still_unresolved & active_final]
        stop_idx[end_rows] = t
        used_pkts[end_rows] = observed_packets[end_rows, t]
        reasons[end_rows.detach().cpu().numpy()] = "flow_end"

    assert torch.all(dynamic_preds >= 0), "Unresolved flows remain"
    return ReplayOutput(
        fixed_preds=fixed_preds.cpu().numpy(),
        dynamic_preds=dynamic_preds.cpu().numpy(),
        stop_indices=stop_idx.cpu().numpy(),
        used_packets=used_pkts.cpu().numpy(),
        stop_reasons=reasons,
    )


# ---------------------------------------------------------------------------
# Full replay
# ---------------------------------------------------------------------------

def replay_on_test(
    run_dir: str | Path,
    output_dir: str | Path,
    device: str | torch.device,
    batch_size: int = 128,
    num_workers: int = 4,
) -> Path:
    """Load a trained model and replay on the untouched test set."""
    run_dir = Path(run_dir)
    output_dir = Path(output_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output exists: {output_dir}")

    dev = torch.device(device)

    # Load config
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    source = Path(config["source_path"])
    num_classes = config["num_classes"]
    seed = config["seed"]

    # Load data
    X, y = load_cw_data(source)
    splits = load_splits(run_dir / "splits.npz", y)
    norm = NormalizationStats.load(run_dir / "normalization.npz")

    # Load model
    ckpt = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
    model = StreamingModel(
        num_classes=num_classes,
        input_channels=len(norm.taf_mean),
        hidden_size=config.get("hidden_size", 256),
        dropout=config.get("dropout", 0.2),
        stop_input_mode=config.get("stop_input_mode", "hidden_uncertainty"),
    ).to(dev)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Load policy
    policy = json.loads((run_dir / "stop_policy.json").read_text(encoding="utf-8"))
    threshold = policy.get("threshold")

    # Test dataset
    test_ds = OnlineDataset(X, y, splits.test_idx, norm)
    test_loader = make_loader(test_ds, batch_size, False, num_workers, seed)

    # Replay
    fixed_list, dyn_list, stops_list, pkts_list, reasons_list = [], [], [], [], []
    labels_list, ids_list, totals_list = [], [], []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Replaying", unit="batch"):
            wtcm = batch["wtcm"].to(dev, non_blocking=True)
            aux = batch["auxiliary"].to(dev, non_blocking=True)
            mask = batch["valid_mask"].to(dev, non_blocking=True)
            obs = batch["observed_packets"].to(dev, non_blocking=True)

            r = replay_batch(model, wtcm, aux, mask, obs, threshold)

            fixed_list.append(r.fixed_preds)
            dyn_list.append(r.dynamic_preds)
            stops_list.append(r.stop_indices)
            pkts_list.append(r.used_packets)
            reasons_list.append(r.stop_reasons)
            labels_list.append(batch["label"].numpy())
            ids_list.append(batch["row_id"].numpy())
            # Total packets = observed_packets at flow_end
            last = mask.sum(dim=1) - 1
            totals_list.append(
                obs[torch.arange(len(obs), device=dev), last].cpu().numpy()
            )

    fixed = np.concatenate(fixed_list)
    dynamic = np.concatenate(dyn_list)
    stops = np.concatenate(stops_list)
    pkts = np.concatenate(pkts_list)
    reasons = np.concatenate(reasons_list)
    true_labels = np.concatenate(labels_list).astype(np.int64)
    ids = np.concatenate(ids_list).astype(np.int64)
    totals = np.concatenate(totals_list).astype(np.int64)

    # Write outputs
    with atomic_output_directory(output_dir) as staging:
        # Fixed packet metrics
        fixed_rows = []
        for t, cp in enumerate(PACKET_CHECKPOINTS):
            m = _classification_metrics(true_labels, fixed[:, t])
            fixed_rows.append({"step_index": t, "checkpoint_packets": cp, **m})
        with (staging / "fixed_packet_metrics.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fixed_rows[0].keys())
            w.writeheader()
            w.writerows(fixed_rows)

        # Dynamic metrics
        dyn_cls = _classification_metrics(true_labels, dynamic)
        dyn_acq = _acquisition_metrics(pkts)
        write_json(staging / "dynamic_metrics.json", {
            "classification": dyn_cls,
            "acquisition": dyn_acq,
            "policy": policy,
        })

        # Predictions CSV
        with (staging / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "row_id", "true_label", "predicted_label", "stop_index",
                "observed_packets", "total_packets", "stop_reason",
            ])
            w.writeheader()
            for rid, tl, pl, si, op, tp, sr in zip(
                ids, true_labels, dynamic, stops, pkts, totals, reasons
            ):
                w.writerow({
                    "row_id": int(rid), "true_label": int(tl),
                    "predicted_label": int(pl), "stop_index": int(si),
                    "observed_packets": int(op), "total_packets": int(tp),
                    "stop_reason": str(sr),
                })

        # Per-class accuracy
        pc = _per_class_accuracy(true_labels, dynamic, num_classes)
        with (staging / "per_class_accuracy.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["class_label", "support", "correct", "accuracy"])
            w.writeheader()
            w.writerows(pc)

        # Classification report
        report = classification_report(true_labels, dynamic,
                                       labels=np.arange(num_classes), zero_division=0)
        (staging / "classification_report.txt").write_text(report, encoding="utf-8")

        # Confusion matrix
        cm = confusion_matrix(true_labels, dynamic, labels=np.arange(num_classes))
        with (staging / "confusion_matrix.npy").open("wb") as f:
            np.save(f, cm, allow_pickle=False)

        # Contract
        write_json(staging / "run_contract.json", {
            "source_run": str(run_dir.resolve()),
            "test_samples": len(true_labels),
            "batch_size": batch_size,
            "num_workers": num_workers,
        })

    return output_dir
