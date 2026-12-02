"""Inference latency and timing measurement for our model and baselines."""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from tqdm import tqdm

from mywf.data import (
    CHECKPOINT_COUNT,
    NormalizationStats,
    load_cw_data,
    load_splits,
)
from mywf.model import StreamingModel
from mywf.features import dir_sequence_at_checkpoint
from mywf.utils import canonical_json_sha256
from mywf.compute_timing import (
    amp_enabled, configure_compute, runtime_environment, decision_summary, fixed_prefix_costs,
)


@dataclass(frozen=True)
class DeploymentBatch:
    predictions: np.ndarray
    stop_indices: np.ndarray
    observed_packets: np.ndarray


@dataclass(frozen=True)
class TotalTestContract:
    config: dict[str, Any]
    X: np.ndarray
    y: np.ndarray
    test_indices: np.ndarray
    test_index_fingerprint: str
    normalization: NormalizationStats
    stop_threshold: float | None


def load_total_test_contract(
    our_run: str | Path,
) -> TotalTestContract:
    """Load the frozen CW source, test rows, normalization, and policy."""
    run_dir = Path(our_run)
    required = (
        "config.json",
        "best_model.pt",
        "splits.npz",
        "normalization.npz",
        "stop_policy.json",
    )
    for name in required:
        if not (run_dir / name).is_file():
            raise FileNotFoundError(run_dir / name)

    config = json.loads(
        (run_dir / "config.json").read_text(encoding="utf-8")
    )
    source = Path(config["source_path"])
    X, y = load_cw_data(source)

    with np.load(run_dir / "splits.npz", allow_pickle=False) as payload:
        frozen_test = np.asarray(payload["test_idx"], dtype=np.int64)
    valid_test = (
        frozen_test.ndim == 1
        and frozen_test.size > 0
        and len(np.unique(frozen_test)) == len(frozen_test)
        and int(frozen_test.min()) >= 0
        and int(frozen_test.max()) < len(X)
    )
    if not valid_test:
        raise ValueError("test indices are empty, duplicated, or out of range")
    try:
        splits = load_splits(run_dir / "splits.npz", y)
    except (AssertionError, IndexError) as error:
        raise ValueError("test indices violate the frozen split contract") from error
    if not np.array_equal(splits.test_idx, frozen_test):
        raise ValueError("test indices changed while loading splits")

    normalization = NormalizationStats.load(
        run_dir / "normalization.npz"
    )
    if normalization.split_fingerprint != splits.fingerprint():
        raise ValueError("normalization does not match the frozen splits")
    stop_policy = json.loads(
        (run_dir / "stop_policy.json").read_text(encoding="utf-8")
    )
    raw_threshold = stop_policy.get("threshold")
    threshold = None if raw_threshold is None else float(raw_threshold)
    return TotalTestContract(
        config=config,
        X=X,
        y=y,
        test_indices=frozen_test,
        test_index_fingerprint=canonical_json_sha256(
            frozen_test.tolist()
        ),
        normalization=normalization,
        stop_threshold=threshold,
    )


def make_raw_index_timing_loader(
    test_indices: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> torch.utils.data.DataLoader:
    indices = torch.from_numpy(
        np.asarray(test_indices, dtype=np.int64).copy()
    )
    dataset = torch.utils.data.TensorDataset(indices)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )


def predict_our_end_to_end_pass(
    model: StreamingModel,
    loader: torch.utils.data.DataLoader,
    X: np.ndarray,
    normalization: NormalizationStats,
    device: torch.device,
    threshold: float | None,
    *, precision: str | None = None, return_details: bool = False,
) -> np.ndarray | DeploymentBatch:
    predictions: list[np.ndarray] = []
    stops, packets = [], []
    amp = amp_enabled(precision or ('amp' if device.type == 'cuda' else 'fp32'), device.type)
    with torch.inference_mode():
        for (row_indices,) in loader:
            with torch.autocast(device_type=device.type, enabled=amp):
                output = infer_early_stop_raw_batch(
                    model,
                    X,
                    row_indices,
                    normalization,
                    device,
                    threshold,
                )
            predictions.append(output.predictions)
            if return_details:
                stops.append(output.stop_indices)
                packets.append(output.observed_packets)
    if not predictions:
        raise ValueError("timing loader is empty")
    result = np.concatenate(predictions).astype(np.int64, copy=False)
    if return_details:
        return DeploymentBatch(result, np.concatenate(stops), np.concatenate(packets))
    return result


def predict_baseline_end_to_end_pass(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    X: np.ndarray,
    max_len: int,
    device: torch.device,
    *, precision: str | None = None, packet_budget: int = 10000,
    return_details: bool = False, packet_costs: np.ndarray | None = None,
) -> np.ndarray | DeploymentBatch:
    predictions: list[np.ndarray] = []
    packets = []
    if packet_budget < 1:
        raise ValueError('packet_budget must be positive')
    amp = amp_enabled(precision or ('amp' if device.type == 'cuda' else 'fp32'), device.type)
    with torch.inference_mode():
        for (row_indices,) in loader:
            rows = row_indices.detach().cpu().numpy().astype(
                np.int64, copy=False
            )
            features = np.stack(
                [
                    dir_sequence_at_checkpoint(
                        X[int(row)], packet_budget, max_len
                    )
                    for row in rows
                ]
            ).astype(np.float32, copy=False)
            values = torch.from_numpy(features[:, None, :]).to(
                device, non_blocking=True
            )
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(values)
            predictions.append(logits.argmax(dim=1).cpu().numpy())
            if return_details:
                packets.extend(packet_costs[rows] if packet_costs is not None
                               else fixed_prefix_costs(X[rows], packet_budget))
    if not predictions:
        raise ValueError("timing loader is empty")
    result = np.concatenate(predictions).astype(np.int64, copy=False)
    if return_details:
        return DeploymentBatch(result, np.full(len(result), -1), np.asarray(packets))
    return result


def infer_early_stop_raw_batch(
    model: StreamingModel,
    X: np.ndarray,
    row_indices: torch.Tensor,
    normalization: NormalizationStats,
    device: torch.device,
    threshold: float | None,
) -> DeploymentBatch:
    """Decode, featurize, and infer only unresolved flows at each step."""
    rows = np.asarray(
        row_indices.detach().cpu().numpy(), dtype=np.int64
    )
    from CountMamba.experiment_core import validate_pairs
    from mywf.features import feature_spec
    from mywf.wtcm import build_flow_wtcm_step

    feature_spec(X)
    decoded = [validate_pairs(X[int(row)]) for row in rows]
    batch_size = len(decoded)
    state = torch.zeros(
        1, batch_size, model.hidden_size, device=device, dtype=torch.float32
    )
    unresolved = torch.ones(batch_size, dtype=torch.bool, device=device)
    predictions = torch.full(
        (batch_size,), -1, dtype=torch.long, device=device
    )
    stop_indices = torch.full(
        (batch_size,), -1, dtype=torch.long, device=device
    )
    used_packets = torch.zeros(
        batch_size, dtype=torch.long, device=device
    )

    for step in range(CHECKPOINT_COUNT):
        active_positions = torch.nonzero(
            unresolved, as_tuple=False
        ).flatten()
        if active_positions.numel() == 0:
            break

        active_cpu = active_positions.detach().cpu().tolist()
        features = [build_flow_wtcm_step(decoded[pos], step) for pos in active_cpu]
        valid_positions = [
            index for index, item in enumerate(features) if item.valid
        ]
        if not valid_positions:
            continue
        if len(valid_positions) != len(features):
            raise RuntimeError("unresolved flow has no valid checkpoint")

        wtcm_values = np.stack([item.matrix for item in features]).astype(
            np.float32, copy=False
        )
        auxiliary_values = np.stack(
            [item.auxiliary for item in features]
        ).astype(np.float32, copy=False)
        wtcm_values = (
            wtcm_values
            - normalization.taf_mean[None, :, None]
        ) / normalization.taf_std[None, :, None]
        auxiliary_values = (
            auxiliary_values - normalization.aux_mean[None, :]
        ) / normalization.aux_std[None, :]

        wtcm = torch.from_numpy(
            np.asarray(wtcm_values, dtype=np.float32)
        ).to(device, non_blocking=True)
        auxiliary = torch.from_numpy(
            np.asarray(auxiliary_values, dtype=np.float32)
        ).to(device, non_blocking=True)
        output = model.forward_step(
            wtcm,
            auxiliary,
            state.index_select(1, active_positions),
        )
        if state.dtype != output.state.dtype:
            state = state.to(output.state.dtype)
        state = state.index_copy(1, active_positions, output.state)
        step_predictions = output.logits.argmax(dim=1)
        final = torch.tensor(
            [item.flow_end for item in features],
            dtype=torch.bool,
            device=device,
        )

        if threshold is not None:
            crossing = (
                ~final
                & (torch.sigmoid(output.stop_logit) >= float(threshold))
            )
            crossing_positions = torch.nonzero(
                crossing, as_tuple=False
            ).flatten()
            if crossing_positions.numel():
                resolved_rows = active_positions.index_select(
                    0, crossing_positions
                )
                predictions[resolved_rows] = step_predictions.index_select(
                    0, crossing_positions
                )
                stop_indices[resolved_rows] = step
                crossing_cpu = crossing_positions.detach().cpu().tolist()
                observed = torch.tensor(
                    [features[pos].observed_packets for pos in crossing_cpu],
                    dtype=torch.long,
                    device=device,
                )
                used_packets[resolved_rows] = observed
                unresolved[resolved_rows] = False

        still_active = unresolved.index_select(0, active_positions)
        final_positions = torch.nonzero(
            still_active & final, as_tuple=False
        ).flatten()
        if final_positions.numel():
            resolved_rows = active_positions.index_select(0, final_positions)
            predictions[resolved_rows] = step_predictions.index_select(
                0, final_positions
            )
            stop_indices[resolved_rows] = step
            final_cpu = final_positions.detach().cpu().tolist()
            observed = torch.tensor(
                [features[pos].observed_packets for pos in final_cpu],
                dtype=torch.long,
                device=device,
            )
            used_packets[resolved_rows] = observed
            unresolved[resolved_rows] = False

    if torch.any(unresolved):
        raise RuntimeError("end-to-end inference left unresolved flows")
    return DeploymentBatch(
        predictions=predictions.cpu().numpy(),
        stop_indices=stop_indices.cpu().numpy(),
        observed_packets=used_packets.cpu().numpy(),
    )


def _gpu_memory_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    return 0.0


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_complete_test_passes(
    model_name: str,
    predict_once: Callable[[], np.ndarray | DeploymentBatch],
    test_samples: int,
    test_index_fingerprint: str,
    device: torch.device,
    batch_size: int,
    warmup_passes: int = 1,
    repeats: int = 5,
    protocol: str = "total_test_deployment",
    precision: str | None = None,
    labels: np.ndarray | None = None,
) -> dict[str, Any]:
    """Measure repeated complete test-set prediction passes."""
    if test_samples <= 0:
        raise ValueError("test_samples must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if warmup_passes < 0:
        raise ValueError("warmup_passes must be non-negative")
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    if not protocol:
        raise ValueError("protocol must be non-empty")
    precision = precision or ('amp' if device.type == 'cuda' else 'fp32')
    amp = amp_enabled(precision, device.type)
    def unpack(output):
        return output.predictions if isinstance(output, DeploymentBatch) else output

    for _ in range(warmup_passes):
        warmup_predictions = np.asarray(unpack(predict_once()), dtype=np.int64)
        if warmup_predictions.shape != (test_samples,):
            raise ValueError("warmup predictions do not match test_samples")
    _synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    durations: list[float] = []
    prediction_fingerprint: str | None = None
    decision_fingerprint = None
    for _ in range(repeats):
        _synchronize(device)
        started = time.perf_counter()
        output = predict_once()
        _synchronize(device)
        durations.append(time.perf_counter() - started)
        predictions = np.asarray(unpack(output), dtype=np.int64)
        if predictions.shape != (test_samples,):
            raise ValueError("predictions do not match test_samples")
        fingerprint = canonical_json_sha256(predictions.tolist())
        if prediction_fingerprint is None:
            prediction_fingerprint = fingerprint
        elif fingerprint != prediction_fingerprint:
            raise RuntimeError(
                "prediction fingerprint changed across timing repeats"
            )
        if isinstance(output, DeploymentBatch):
            fingerprint = canonical_json_sha256(dict(
                predictions=predictions.tolist(), packets=output.observed_packets.tolist(),
                steps=output.stop_indices.tolist()))
            if decision_fingerprint is not None and fingerprint != decision_fingerprint:
                raise RuntimeError('stop positions or packet costs changed across timing repeats')
            decision_fingerprint = fingerprint

    values = np.asarray(durations, dtype=np.float64)
    mean_seconds = float(values.mean())
    result = {
        "model": model_name,
        "protocol": protocol,
        "test_samples": int(test_samples),
        "test_index_fingerprint": str(test_index_fingerprint),
        "batch_size": int(batch_size),
        "warmup_passes": int(warmup_passes),
        "repeats": int(repeats),
        "device": str(device),
        "amp": amp, "precision": precision,
        "hardware": runtime_environment(torch, device),
        "total_seconds_per_repeat": values.tolist(),
        "mean_total_seconds": mean_seconds,
        "std_total_seconds": float(values.std()),
        "median_total_seconds": float(np.median(values)),
        "min_total_seconds": float(values.min()),
        "max_total_seconds": float(values.max()),
        "throughput_flows_per_second": float(test_samples / mean_seconds),
        "peak_gpu_mb": torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0,
        "prediction_fingerprint": prediction_fingerprint,
    }
    if labels is not None and isinstance(output, DeploymentBatch):
        result.update(decision_summary(labels, output.predictions, output.observed_packets))
        result['decision_fingerprint'] = decision_fingerprint
    return result


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _load_baseline_for_timing(
    model_name: str,
    model_path: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, int]:
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    checkpoint = torch.load(
        model_path, map_location="cpu", weights_only=False
    )
    config = checkpoint["model_config"]
    num_classes = int(config["num_classes"])
    max_len = int(config["max_len"])
    sys.path.insert(0, str(Path(__file__).parent.parent / "baseline"))
    from AWF import AWF
    from BAPM import BAPM
    from DF import DF
    from NetCLR import NetCLR
    from TF import TF
    from TMWF import TMWF

    constructors = {
        "AWF": AWF,
        "DF": DF,
        "BAPM": BAPM,
        "TF": TF,
        "TMWF": TMWF,
        "NetCLR": NetCLR,
    }
    if model_name not in constructors:
        raise ValueError(f"unsupported baseline: {model_name}")
    model = constructors[model_name](num_classes).to(device)
    if model_name == "TF":
        model = torch.nn.Sequential(
            model, torch.nn.Linear(64, num_classes).to(device)
        )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, max_len


def measure_end_to_end_suite(
    our_run: str | Path,
    baseline_names: Sequence[str],
    baseline_dir: str | Path | None,
    include_ours: bool,
    device: str | torch.device,
    batch_size: int = 128,
    warmup_passes: int = 1,
    repeats: int = 5,
    precision: str = "fp32",
    baseline_packets: int = 10000,
) -> dict[str, dict[str, Any]]:
    """Measure raw in-memory traces through complete CPU predictions."""
    if not include_ours and not baseline_names:
        raise ValueError("at least one model must be selected for timing")
    dev = _resolve_device(device)
    amp_enabled(precision, dev.type)
    configure_compute(torch)
    contract = load_total_test_contract(our_run)
    test_samples = len(contract.test_indices)
    test_fingerprint = contract.test_index_fingerprint
    # Materialize only RAW test rows, never features/embeddings. All methods
    # start from RAM just like CountMamba and the native Holmes timing entry.
    raw = np.array(contract.X[contract.test_indices], copy=True)
    labels = np.asarray(contract.y[contract.test_indices])
    raw_loader = make_raw_index_timing_loader(np.arange(test_samples), batch_size, dev)
    results: dict[str, dict[str, Any]] = {}
    run_dir = Path(our_run)

    if include_ours:
        config = contract.config
        model = StreamingModel(
            num_classes=int(config.get("num_classes", 95)),
            input_channels=len(contract.normalization.taf_mean),
            hidden_size=int(config.get("hidden_size", 256)),
            dropout=float(config.get("dropout", 0.2)),
            stop_input_mode=config.get(
                "stop_input_mode", "hidden_uncertainty"
            ),
        ).to(dev)
        checkpoint = torch.load(
            run_dir / "best_model.pt",
            map_location="cpu",
            weights_only=False,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        results["Ours"] = measure_complete_test_passes(
            model_name="Ours",
            predict_once=lambda: predict_our_end_to_end_pass(
                model,
                raw_loader,
                raw,
                contract.normalization,
                dev,
                contract.stop_threshold,
                precision=precision, return_details=True,
            ),
            test_samples=test_samples,
            test_index_fingerprint=test_fingerprint,
            device=dev,
            batch_size=batch_size,
            warmup_passes=warmup_passes,
            repeats=repeats,
            protocol="end_to_end_test_deployment",
            precision=precision, labels=labels,
        )
        results['Ours'].update(policy='native learned stopping', stop_threshold=contract.stop_threshold,
                               timing_scope='in-memory raw traces -> features -> model -> CPU first decisions',
                               excluded='disk/model loading, packet-arrival waiting, metrics and serialization')
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    baseline_root = Path(baseline_dir or "runs/baselines")
    packet_costs = fixed_prefix_costs(raw, baseline_packets) if baseline_names else None
    for model_name in baseline_names:
        model, max_len = _load_baseline_for_timing(
            model_name,
            baseline_root / model_name / "best_model.pt",
            dev,
        )
        results[model_name] = measure_complete_test_passes(
            model_name=model_name,
            predict_once=lambda model=model, max_len=max_len: (
                predict_baseline_end_to_end_pass(
                    model,
                    raw_loader,
                    raw,
                    max_len,
                    dev,
                    precision=precision, packet_budget=baseline_packets, return_details=True,
                    packet_costs=packet_costs,
                )
            ),
            test_samples=test_samples,
            test_index_fingerprint=test_fingerprint,
            device=dev,
            batch_size=batch_size,
            warmup_passes=warmup_passes,
            repeats=repeats,
            protocol="end_to_end_test_deployment",
            precision=precision, labels=labels,
        )
        results[model_name].update(policy='fixed packet prefix', packet_budget=baseline_packets,
                                  feature_packet_limit=max_len,
                                  timing_scope='in-memory raw traces -> DIR -> model -> CPU class',
                                  excluded='disk/model loading, packet-arrival waiting, metrics and serialization')
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return results
