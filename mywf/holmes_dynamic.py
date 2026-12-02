"""Native Holmes first-decision evaluation with existing 3,000-packet models.

Scheduling and accounting need only NumPy. The official encoder and TAF
implementation are imported lazily by the server-side command.
"""
from __future__ import annotations

from dataclasses import dataclass
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np


FEATURE_PACKET_LIMIT = 3000
OPENWORLD_REJECT_THRESHOLD = 1e-2


def dataset_defaults(dataset):
    from mywf.unified_data import dataset_source

    source = Path(dataset_source(dataset))
    return source.as_posix(), source.with_suffix(".splits.npz").as_posix()


def domain_metadata(dataset):
    open_world = dataset == "OW"
    return {
        "dataset": dataset,
        "scenario": "open_world" if open_world else "closed_world",
        "terminal_rule": ("radius_adjusted_nearest_centroid_with_unknown_rejection"
                          if open_world else "closed_world_radius_adjusted_nearest_centroid"),
        "openworld_reject_threshold": OPENWORLD_REJECT_THRESHOLD if open_world else None,
        "early_unmonitored_rejection": False,
    }


def validate_source_partitions(source, splits, labels, dataset):
    from mywf.unified_data import fixed_split_arrays
    from mywf.native_protocol import canonical_splits
    fixed = fixed_split_arrays(source, labels)
    if fixed is None:
        return
    scenario = 'open-world' if dataset == 'OW' else 'closed-world'
    actual = canonical_splits(splits, labels, scenario=scenario)
    for role in ('train','model_val','calibration','test'):
        if not np.array_equal(actual[role],fixed[role+'_idx']):
            raise ValueError('Holmes indices differ from the unified dataset partitions')


@dataclass(frozen=True)
class Observation:
    prefix: np.ndarray
    observed_packets: int
    time_seconds: float
    terminal: bool
    reason: str


def iter_time_observations(
    row, *, interval_seconds, packet_budget=10000,
    feature_limit=FEATURE_PACKET_LIMIT, max_seconds=None,
):
    """Replay time checks from the first packet without seeing future packets.

    Checks with unchanged encoder input can be omitted because Holmes encodes
    the whole prefix deterministically in evaluation mode. The terminal check
    is retained even when the 3,000-packet input cap has already been reached.
    """
    if not math.isfinite(interval_seconds) or interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive and finite")
    if int(packet_budget) != packet_budget or packet_budget < 1:
        raise ValueError("packet_budget must be a positive integer")
    if int(feature_limit) != feature_limit or feature_limit < 1:
        raise ValueError("feature_limit must be a positive integer")
    if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be positive and finite")

    values = np.asarray(row)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("a trace must be a finite one-dimensional signed timestamp array")
    padding = np.flatnonzero(values == 0)
    if padding.size:
        first = int(padding[0])
        if np.any(values[first:] != 0):
            raise ValueError("padding zeros must be trailing")
        values = values[:first]
    if not values.size:
        raise ValueError("a trace must contain at least one packet")

    raw_count = len(values)
    values = values[:int(packet_budget)].astype(np.float64, copy=True)
    timestamps = np.abs(values)
    if np.any(np.diff(timestamps) < -1e-4):
        raise ValueError("timestamp regression exceeds the shared 0.1 ms tolerance")
    np.maximum.accumulate(timestamps, out=timestamps)
    values = np.copysign(timestamps, values)
    start = float(timestamps[0])
    end = float(timestamps[-1])
    reason = "packet_budget" if raw_count >= packet_budget else "FlowEnd"
    if max_seconds is not None and start + max_seconds < end:
        end = start + max_seconds
        reason = "time_limit"
    terminal_count = int(np.searchsorted(timestamps, end, side="right"))

    relevant_times = timestamps[:min(terminal_count, int(feature_limit))]
    # Find the first grid boundary on or after each relevant arrival. Compare
    # actual floating-point boundaries instead of allowing a future packet via
    # a rounding tolerance.
    ticks = np.maximum(1.0, np.floor((relevant_times - start) / interval_seconds))
    ticks += (start + ticks * interval_seconds < relevant_times)
    last_features = 0
    for tick in np.unique(ticks):
        deadline = start + float(tick) * interval_seconds
        if deadline >= end:
            break
        observed = int(np.searchsorted(timestamps, deadline, side="right"))
        features = min(observed, int(feature_limit))
        if features == last_features:
            continue
        last_features = features
        yield Observation(values[:features], observed, deadline - start, False, "check")
    yield Observation(
        values[:min(terminal_count, int(feature_limit))], terminal_count,
        end - start, True, reason,
    )


def spatial_decisions(embeddings, centroids, radii, *, terminal=False):
    """Radius acceptance before FlowEnd, adjusted nearest centroid at FlowEnd."""
    embeddings = np.asarray(embeddings, dtype=np.float64)
    centroids = np.asarray(centroids, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    if (embeddings.ndim != 2 or centroids.ndim != 2 or not len(centroids)
            or embeddings.shape[1] != centroids.shape[1]
            or radii.shape != (len(centroids),)):
        raise ValueError("embedding, centroid or radius shapes do not match")
    if (not np.isfinite(embeddings).all() or not np.isfinite(centroids).all()
            or not np.isfinite(radii).all() or np.any(radii < 0)):
        raise ValueError("spatial values must be finite and radii nonnegative")
    left_norm = np.linalg.norm(embeddings, axis=1, keepdims=True)
    right_norm = np.linalg.norm(centroids, axis=1, keepdims=True)
    left = np.divide(embeddings, left_norm, out=np.zeros_like(embeddings), where=left_norm > 0)
    right = np.divide(centroids, right_norm, out=np.zeros_like(centroids), where=right_norm > 0)
    adjusted = 1.0 - np.clip(left @ right.T, -1.0, 1.0) - radii[None]
    inside = adjusted <= 0
    accepted = np.any(inside, axis=1)
    predictions = np.argmin(adjusted, axis=1)
    # Native early acceptance visits website regions in order. Terminal CW
    # classification instead preserves the existing adjusted argmin rule,
    # including when cosine-distance acceptance regions overlap.
    early = accepted & ~np.broadcast_to(np.asarray(terminal, dtype=bool), accepted.shape)
    predictions[early] = np.argmax(inside[early], axis=1)
    distances = adjusted[np.arange(len(predictions)), predictions]
    return predictions, accepted, distances


def evaluate_dynamic(
    rows, labels, sample_ids, encode, centroids, radii, *, interval_seconds,
    packet_budget=10000, max_seconds=None, batch_size=128, progress=None,
    open_world=False,
):
    """Return one frozen first decision per flow; encode accepts prefix batches."""
    ids = np.asarray(sample_ids, dtype=np.int64)
    labels = np.asarray(labels)
    if (ids.ndim != 1 or not len(ids) or len(np.unique(ids)) != len(ids)
            or np.any(ids < 0) or np.any(ids >= len(rows))):
        raise ValueError("sample_ids must be nonempty, unique and in range")
    if open_world and len(centroids) != 95:
        raise ValueError("native open-world Holmes requires 95 monitored centroids")
    if (labels.shape != (len(rows),) or labels.dtype.kind not in "iu"
            or np.any(labels < 0) or np.any(labels >= len(centroids) + int(open_world))):
        raise ValueError("labels must match the monitored classes and optional unknown label")
    if int(batch_size) != batch_size or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    records = {}
    for start in range(0, len(ids), int(batch_size)):
        chunk = ids[start:start + int(batch_size)]
        active = {
            int(index): iter_time_observations(
                rows[int(index)], interval_seconds=interval_seconds,
                packet_budget=packet_budget, max_seconds=max_seconds,
            ) for index in chunk
        }
        cached = {}
        while active:
            frames = {index: next(iterator) for index, iterator in active.items()}
            changed = [index for index, frame in frames.items()
                       if index not in cached or cached[index][0] != len(frame.prefix)]
            if changed:
                vectors = np.asarray(encode([frames[index].prefix for index in changed]))
                if vectors.ndim != 2 or len(vectors) != len(changed):
                    raise ValueError("encoder must return one embedding per prefix")
                for index, vector in zip(changed, vectors):
                    cached[index] = (len(frames[index].prefix), vector)
            order = list(frames)
            predictions, accepted, distances = spatial_decisions(
                np.stack([cached[index][1] for index in order]), centroids, radii,
                terminal=np.array([frames[index].terminal for index in order]),
            )
            for index, prediction, accept, distance in zip(order, predictions, accepted, distances):
                frame = frames[index]
                if frame.terminal or accept:
                    if open_world and frame.terminal and distance > OPENWORLD_REJECT_THRESHOLD:
                        prediction = 95
                    records[index] = {
                        "sample_id": index, "label": int(labels[index]),
                        "prediction": int(prediction),
                        "observed_packets": frame.observed_packets,
                        "feature_packets": len(frame.prefix),
                        "decision_time_seconds": frame.time_seconds,
                        "terminal": frame.terminal,
                        "reason": frame.reason if frame.terminal else "radius_accept",
                        "adjusted_distance": float(distance),
                    }
                    del active[index]
                    del cached[index]
                    if progress is not None:
                        progress(1)
    return [records[int(index)] for index in ids]


def summarize_decisions(records, *, num_classes, open_world=False):
    if not records or num_classes < 1:
        raise ValueError("nonempty decisions and positive num_classes are required")
    labels = np.array([row["label"] for row in records], dtype=np.int64)
    predictions = np.array([row["prediction"] for row in records], dtype=np.int64)
    if np.any(labels < 0) or np.any(predictions < 0) or np.any(labels >= num_classes) or np.any(predictions >= num_classes):
        raise ValueError("decision labels are outside the closed-world class space")
    true_positive = np.bincount(labels[labels == predictions], minlength=num_classes)
    denominator = np.bincount(labels, minlength=num_classes) + np.bincount(predictions, minlength=num_classes)
    f1 = np.divide(2 * true_positive, denominator,
                   out=np.zeros(num_classes, dtype=np.float64), where=denominator > 0)
    packets = np.array([row["observed_packets"] for row in records], dtype=np.float64)
    result = {
        "accuracy": float(np.mean(labels == predictions)),
        "macro_f1": float(f1.mean()),
        "mean_packets": float(packets.mean()),
        "p90_packets": float(np.quantile(packets, 0.9)),
        "early_acceptance_rate": float(np.mean([not row["terminal"] for row in records])),
        "mean_feature_packets": float(np.mean([row["feature_packets"] for row in records])),
        "test_count": len(records),
    }
    if open_world:
        from mywf.native_protocol import openworld_decision_metrics
        if num_classes != 96:
            raise ValueError("native open-world Holmes output has 96 labels")
        result.update(openworld_decision_metrics(
            labels, predictions, packets,
            terminal=np.array([row["terminal"] for row in records]), num_monitored=95,
        ))
    else:
        counts_true = np.bincount(labels, minlength=num_classes)
        counts_pred = np.bincount(predictions, minlength=num_classes)
        result["macro_precision"] = float(np.divide(true_positive, counts_pred,
            out=np.zeros(num_classes), where=counts_pred > 0).mean())
        result["macro_recall"] = float(np.divide(true_positive, counts_true,
            out=np.zeros(num_classes), where=counts_true > 0).mean())
    return result


def validate_split_contract(contract, splits, labels, *, dataset=None):
    """Compare saved roles with the existing Holmes training contract.

    The fingerprint format is the one already written by mywf.holmes.
    Absolute source paths are not compared because files move to AutoDL.
    """
    if dataset is not None:
        # Original contracts record source_path, not a fabricated dataset field.
        # Ignore the machine-specific parent while retaining the source domain.
        source_name = str(contract.get("source_path", "")).replace("\\", "/").split("/")[-1]
        if source_name.lower() != Path(dataset_defaults(dataset)[0]).name.lower():
            raise ValueError("Holmes contract source domain does not match --dataset")
    if dataset == "OW":
        return _validate_openworld_contract(contract, splits, labels)
    labels = np.asarray(labels)
    if labels.ndim != 1 or not np.array_equal(np.unique(labels), np.arange(len(np.unique(labels)))):
        raise ValueError("source labels must be consecutive closed-world classes")
    roles = {}
    for name in ("train", "model_val", "calibration", "test"):
        indices = np.asarray(splits[f"{name}_idx"])
        if (indices.ndim != 1 or not len(indices) or indices.dtype.kind not in "iu"
                or np.any(indices < 0) or np.any(indices >= len(labels))):
            raise ValueError(f"invalid shared split: {name}")
        if not np.array_equal(np.unique(labels[indices]), np.unique(labels)):
            raise ValueError(f"shared split {name} does not cover all classes")
        roles[name] = indices.astype(np.int64, copy=False)
    merged = np.concatenate(list(roles.values()))
    if not np.array_equal(np.sort(merged), np.arange(len(labels))):
        raise ValueError("shared splits must be disjoint and cover the source")
    if int(contract["seed"]) != int(np.asarray(splits["seed"]).item()):
        raise ValueError("Holmes split contract seed does not match")
    for role, name in (("train", "train"), ("valid", "model_val"), ("test", "test")):
        indices = roles[name]
        fingerprint = hashlib.sha256(np.ascontiguousarray(indices).tobytes()).hexdigest()
        if (contract.get(f"{role}_count") != len(indices)
                or contract.get(f"{role}_fingerprint") != fingerprint):
            raise ValueError(f"existing Holmes split contract does not match {role} indices")
    return roles["test"]


def _canonical_digest(payload):
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _validate_openworld_contract(contract, splits, labels):
    from mywf.native_protocol import canonical_splits
    if (contract.get("protocol") != "monitored_only_spatial_rejection"
            or contract.get("training_class_count") != 95
            or contract.get("unknown_training_samples") != 0
            or contract.get("unknown_output_label") != 95):
        raise ValueError("Holmes OW contract must describe monitored-only 95-class training")
    canonical_splits(splits, labels, scenario="open-world", monitored_classes=95)
    payload = {f"{kind}_{role}_idx": np.asarray(splits[f"{kind}_{role}_idx"]).tolist()
               for kind in ("known", "unknown")
               for role in ("train", "model_val", "calibration", "test")}
    payload["seed"] = int(np.asarray(splits["seed"]).item())
    if contract.get("split_fingerprint") != _canonical_digest(payload):
        raise ValueError("Holmes OW contract split fingerprint does not match")
    test = np.sort(np.concatenate([splits["known_test_idx"], splits["unknown_test_idx"]]))
    for role, key in (("train", "train"), ("valid", "model_val"),
                      ("calibration", "calibration"), ("test", "test")):
        ids = test if role == "test" else np.asarray(splits[f"known_{key}_idx"])
        saved = contract.get("roles", {}).get(role, {})
        space = "known_and_unknown" if role == "test" else "monitored_only"
        if (saved.get("count") != len(ids) or saved.get("fingerprint") != _canonical_digest(ids.tolist())
                or saved.get("label_space") != space):
            raise ValueError(f"Holmes OW contract does not match {role}")
    return test


def measure_dynamic_passes(
    rows, labels, sample_ids, encode, centroids, radii, *, interval_seconds,
    packet_budget=10000, max_seconds=None, batch_size=128, open_world=False,
    warmups=1, repeats=5, synchronize=lambda: None, clock=time.perf_counter,
    before_measure=lambda: None, on_repeat=None, on_progress=None,
):
    """Time fresh native replays, including scheduling/TAF and CPU decisions.

    Raw test traces are preloaded before timing. No embeddings or predictions
    survive between passes. Metrics and serialization are outside the timer.
    """
    if int(warmups) != warmups or warmups < 0:
        raise ValueError("warmups must be a nonnegative integer")
    if int(repeats) != repeats or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    ids = np.asarray(sample_ids, dtype=np.int64)
    if (ids.ndim != 1 or not len(ids) or len(np.unique(ids)) != len(ids)
            or np.any(ids < 0) or np.any(ids >= len(rows))):
        raise ValueError("sample_ids must be nonempty, unique and in range")
    raw = np.array(rows[ids], copy=True)
    targets = np.asarray(labels)[ids]
    local_ids = np.arange(len(ids))

    def predict(phase, number):
        completed = 0
        def progress(amount):
            nonlocal completed
            completed += amount
            if on_progress is not None:
                on_progress(phase, number, completed, len(ids))
        if on_progress is not None:
            on_progress(phase, number, 0, len(ids))
        records = evaluate_dynamic(
            raw, targets, local_ids, encode, centroids, radii,
            interval_seconds=interval_seconds, packet_budget=packet_budget,
            max_seconds=max_seconds, batch_size=batch_size, open_world=open_world,
            progress=progress if on_progress is not None else None,
        )
        for record in records:
            record["sample_id"] = int(ids[record["sample_id"]])
        return records

    fields = ("sample_id", "prediction", "observed_packets", "feature_packets",
              "decision_time_seconds", "terminal", "reason")
    reference = None

    def check(records):
        nonlocal reference
        decisions = [tuple(row[key] for key in fields) for row in records]
        if reference is not None and decisions != reference:
            raise RuntimeError("native timing decisions changed across identical passes")
        reference = decisions

    for number in range(int(warmups)):
        check(predict("warmup", number + 1))
    before_measure()
    durations = []
    for repeat in range(int(repeats)):
        synchronize()
        started = clock()
        records = predict("measure", repeat + 1)
        synchronize()
        elapsed = clock() - started
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise RuntimeError("timing clock produced a nonpositive duration")
        durations.append(elapsed)
        check(records)
        if on_repeat is not None:
            on_repeat(repeat + 1, elapsed)
    values = np.asarray(durations)
    metrics = summarize_decisions(
        records, num_classes=len(centroids) + int(open_world), open_world=open_world,
    )
    return {
        "model": "Holmes", "protocol": "native_dynamic_end_to_end",
        "test_samples": len(ids), "test_index_fingerprint": _canonical_digest(ids.tolist()),
        "batch_size": int(batch_size), "warmup_passes": int(warmups),
        "repeats": int(repeats), "total_seconds_per_repeat": durations,
        "mean_total_seconds": float(values.mean()), "std_total_seconds": float(values.std()),
        "median_total_seconds": float(np.median(values)),
        "min_total_seconds": float(values.min()), "max_total_seconds": float(values.max()),
        "throughput_flows_per_second": float(len(ids) / values.mean()),
        "timing_scope": "in-memory raw traces -> time checks -> TAF -> encoder -> spatial rule -> CPU first decisions",
        "excluded": "disk/model loading, packet-arrival waiting, metrics, result serialization",
        "unchanged_prefix_encoding": "reuse within each replay, same as native evaluator",
        **metrics,
    }, records


def verify_dynamic_equivalence(rows, labels, ids, reference_encode, fast_encode,
                               centroids, radii, **policy):
    """Untimed check of the actual policy, not just aggregate accuracy."""
    reference = evaluate_dynamic(rows, labels, ids, reference_encode, centroids, radii, **policy)
    optimized = evaluate_dynamic(rows, labels, ids, fast_encode, centroids, radii, **policy)
    for before, after in zip(reference, optimized):
        if before != after:
            raise RuntimeError(f"TAF optimization changed native decision for sample {before['sample_id']}")
    return {"flows": len(reference), "identical_decisions": True,
            "fields": "class, stop time, packets, terminal reason and spatial distance"}


def export_results(output_dir, records, metadata, *, num_classes, open_world=False,
                   timing=None):
    """Publish metrics and per-flow decisions without replacing prior results."""
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    metrics = summarize_decisions(records, num_classes=num_classes, open_world=open_world)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as scratch:
        staging = Path(scratch) / "results"
        staging.mkdir()
        with (staging / "dynamic_metrics.json").open("x", encoding="utf-8") as stream:
            json.dump({"metadata": metadata, "metrics": metrics}, stream,
                      ensure_ascii=False, indent=2, allow_nan=False)
        columns = ("sample_id", "label", "prediction", "observed_packets",
                   "feature_packets", "decision_time_seconds", "terminal", "reason",
                   "adjusted_distance")
        with (staging / "flow_decisions.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(records)
        if timing is not None:
            with (staging / "timing_results.json").open("x", encoding="utf-8") as stream:
                json.dump({"metadata": metadata, "Holmes": timing}, stream,
                          ensure_ascii=False, indent=2, allow_nan=False)
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        staging.rename(output)
    return metrics


class OfficialHolmesEncoder:
    """Existing full Holmes network with its unchanged TAF preprocessing."""

    def __init__(self, model_path, num_classes, device, precision="fp32"):
        import torch
        from mywf.holmes import _enable_holmes_imports, build_holmes_prefix_taf
        from mywf.compute_timing import configure_compute

        configure_compute(torch)
        _enable_holmes_imports()
        from WFlib.models import Holmes

        selected = "cuda" if device == "auto" and torch.cuda.is_available() else device
        if selected == "auto":
            selected = "cpu"
        self.device = torch.device(selected)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; run in the existing Holmes server environment")
        self.torch = torch
        if precision not in ("fp32", "amp"):
            raise ValueError("precision must be fp32 or amp")
        self.amp = precision == "amp"
        if self.amp and self.device.type != "cuda":
            raise ValueError("AMP requires a CUDA device")
        self.build_taf = build_holmes_prefix_taf
        self.model = Holmes(num_classes)
        state = torch.load(model_path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()

    def __call__(self, prefixes, *, implementation="fast", verify=False):
        features = [self.build_taf(prefix, len(prefix), implementation=implementation)
                    for prefix in prefixes]
        if verify:
            for prefix, feature in zip(prefixes, features):
                reference = self.build_taf(prefix, len(prefix), implementation="reference")
                np.testing.assert_array_equal(feature, reference,
                                              err_msg="optimized Holmes TAF differs from reference")
        taf = np.stack(features)
        with self.torch.inference_mode(), self.torch.autocast(
            device_type=self.device.type, enabled=self.amp,
        ):
            embeddings = self.model(self.torch.from_numpy(taf).to(self.device))
        return embeddings.detach().float().cpu().numpy()


def _positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be positive and finite")
    return number


def _positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("CW", "OW", "FRONT", "WTF-PAD"), default="CW")
    parser.add_argument("--source")
    parser.add_argument("--splits")
    parser.add_argument("--split-contract", required=True,
                        help="split_contract.json from the existing Holmes training data")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--spatial-path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--interval-seconds", required=True, type=_positive_float,
                        help="explicit time-check cadence; no assumed author default")
    parser.add_argument("--packet-budget", type=_positive_int, default=10000,
                        help="actual observation cap, distinct from the 3000-packet model input")
    parser.add_argument("--max-seconds", type=_positive_float,
                        help="optional collection deadline measured from the first packet")
    parser.add_argument("--batch-size", type=_positive_int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--timing", action="store_true",
                        help="time repeated native dynamic replays, not full-input classification")
    parser.add_argument("--precision", choices=("fp32", "amp"), default="fp32")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=_positive_int, default=5)
    parser.add_argument("--verify-optimization", type=int, default=0, metavar="N",
                        help="before timing, compare reference/fast TAF and native decisions on N test flows")
    args = parser.parse_args(argv)
    if args.warmups < 0:
        parser.error("--warmups must be nonnegative")
    if args.verify_optimization < 0:
        parser.error("--verify-optimization must be nonnegative")
    default_source, _ = dataset_defaults(args.dataset)
    args.source = args.source or default_source
    args.splits = args.splits or Path(args.source).with_suffix(".splits.npz").as_posix()
    open_world = args.dataset == "OW"
    for name in ("source", "splits", "split_contract", "model_path", "spatial_path"):
        if not Path(getattr(args, name)).is_file():
            raise FileNotFoundError(getattr(args, name))
    if Path(args.output).exists():
        raise FileExistsError(args.output)

    # This existing NPZ reader memory-maps stored arrays and spools compressed
    # arrays, rather than expanding all raw traces into RAM.
    from Holmes.WFlib.tools.npz_io import open_npz_memmap
    from tqdm import tqdm

    with np.load(args.source, allow_pickle=False) as source:
        labels = np.asarray(source["y"])
    with np.load(args.splits, allow_pickle=False) as source:
        splits = {name: source[name] for name in source.files}
    contract = json.loads(Path(args.split_contract).read_text(encoding="utf-8"))
    validate_source_partitions(args.source, splits, labels, args.dataset)
    test_ids = validate_split_contract(contract, splits, labels, dataset=args.dataset)
    num_classes = 95 if open_world else len(np.unique(labels))
    with np.load(args.spatial_path, allow_pickle=False) as source:
        centroids, radii = np.asarray(source["centroid"]), np.asarray(source["radius"])
    if centroids.ndim != 2 or len(centroids) != num_classes:
        raise ValueError("Holmes centroid classes do not match the selected source domain")
    spatial_decisions(np.zeros((1, centroids.shape[1])), centroids, radii)
    encoder = OfficialHolmesEncoder(args.model_path, num_classes, args.device,
                                    precision=args.precision)

    timing = None
    parity = None
    with open_npz_memmap(args.source, "X") as rows:
        if rows.ndim != 2 or len(rows) != len(labels):
            raise ValueError("source X and y shapes do not match")
        if args.verify_optimization:
            from functools import partial
            print(f"Checking reference/optimized TAF and native decisions on "
                  f"{min(args.verify_optimization, len(test_ids))} flows (outside timing)", flush=True)
            parity = verify_dynamic_equivalence(
                rows, labels, test_ids[:args.verify_optimization],
                partial(encoder, implementation="reference"),
                partial(encoder, implementation="fast", verify=True), centroids, radii,
                interval_seconds=args.interval_seconds, packet_budget=args.packet_budget,
                max_seconds=args.max_seconds, batch_size=args.batch_size, open_world=open_world)
            print("TAF and native decisions match exactly.", flush=True)
        if args.timing:
            torch = encoder.torch
            cuda = encoder.device.type == "cuda"
            print(f"Holmes native timing: {args.precision}, {args.warmups} warmup(s), "
                  f"{args.repeats} repeat(s)", flush=True)
            with tqdm(total=len(test_ids), unit="flow", mininterval=2.) as progress:
                def update_progress(phase, number, done, total):
                    if done == 0:
                        progress.reset(total=total)
                        progress.set_description(f"Holmes {phase} {number}")
                    else:
                        progress.update(done - progress.n)
                timing, records = measure_dynamic_passes(
                    rows, labels, test_ids, encoder, centroids, radii,
                    interval_seconds=args.interval_seconds, packet_budget=args.packet_budget,
                    max_seconds=args.max_seconds, batch_size=args.batch_size,
                    open_world=open_world, warmups=args.warmups, repeats=args.repeats,
                    synchronize=(lambda: torch.cuda.synchronize(encoder.device)) if cuda else (lambda: None),
                    before_measure=(lambda: torch.cuda.reset_peak_memory_stats(encoder.device)) if cuda else (lambda: None),
                    on_progress=update_progress,
                    on_repeat=lambda i, elapsed: tqdm.write(
                        f"Holmes native timing {i}/{args.repeats}: {elapsed:.3f}s"),
                )
            from mywf.compute_timing import runtime_environment
            timing.update(
                device=str(encoder.device), precision=args.precision, amp=encoder.amp,
                hardware=runtime_environment(torch, encoder.device),
                peak_gpu_mb=torch.cuda.max_memory_allocated(encoder.device) / (1024 ** 2) if cuda else 0.,
            )
        else:
            with tqdm(total=len(test_ids), desc="Holmes native dynamic", unit="flow") as progress:
                records = evaluate_dynamic(
                    rows, labels, test_ids, encoder, centroids, radii,
                    interval_seconds=args.interval_seconds, packet_budget=args.packet_budget,
                    max_seconds=args.max_seconds, batch_size=args.batch_size, progress=progress.update,
                    open_world=open_world,
                )
    metadata = {
        "method": "Holmes", "role": "test", **domain_metadata(args.dataset),
        "protocol": "native_radius_acceptance_existing_3000_packet_model",
        "source": str(Path(args.source).resolve()),
        "splits": str(Path(args.splits).resolve()),
        "split_contract": str(Path(args.split_contract).resolve()),
        "model_path": str(Path(args.model_path).resolve()),
        "spatial_path": str(Path(args.spatial_path).resolve()),
        "interval_seconds": args.interval_seconds, "clock_origin": "first_observed_packet",
        "packet_budget": args.packet_budget, "max_seconds": args.max_seconds,
        "feature_packet_limit": FEATURE_PACKET_LIMIT,
        "taf_interval_ms": 40, "taf_max_len": 2000,
        "training_class_count": num_classes,
        "cost": "all packets received through first decision, not only encoder input",
        "device": str(encoder.device), "torch_version": encoder.torch.__version__,
        "numpy_version": np.__version__, "batch_size": args.batch_size,
        "risk_calibration": False, "precision": args.precision,
        "taf_implementation": "vectorized_exact_grid_and_bursts",
        "optimization_check": parity,
    }
    if timing is not None:
        metadata["protocol"] = "native_dynamic_end_to_end"
        metadata["hardware"] = timing["hardware"]
    metrics = export_results(args.output, records, metadata,
                             num_classes=num_classes + int(open_world), open_world=open_world,
                             timing=timing)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Saved native dynamic results to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
