"""Real CUDA execution for native CountMamba paper experiments."""
import json
import hashlib
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from tqdm import tqdm
from mywf.compute_timing import amp_enabled, configure_compute, runtime_environment

from .experiment import write_json, save_outputs, validate_prepared_identity
from .experiment_core import WTCMConfig, FlowOutput, validate_pairs, count_matrix
from .experiment_runtime import (
    require_cuda, PreparedDataset, build_training, build_streaming, run_stream,
)
from .paper import (
    THRESHOLDS, CHECKPOINTS, batch_observations, check_data,
    decision_metrics, measure_passes, write_rows,
)


def load_models(args):
    device = require_cuda(args.device)
    if args.batch_size < 1:
        raise ValueError('batch size must be positive')
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    manifest = json.loads((Path(args.data)/'data_manifest.json').read_text(encoding='utf-8'))
    check_data(args.data,manifest['dataset'])
    checkpoint_path = Path(args.run)/'best_model.pt'
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint['configuration']
    validate_prepared_identity(config, manifest)
    if config.get('data_manifest', {}).get('partition_policy') != manifest['partition_policy']:
        raise ValueError('Model was trained on a different validation protocol')
    model = build_training(config, device)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.eval()
    stream = build_streaming(config, checkpoint['model'], device)
    metadata = dict(config, checkpoint=str(checkpoint_path.resolve()),
                    hardware=dict(gpu=torch.cuda.get_device_name(device), torch=torch.__version__,
                                  cuda=torch.version.cuda, numpy=np.__version__),
                    evaluation_batch_size=args.batch_size, role='test', risk_calibration=False)
    return device, config, model, stream, metadata


def select_cache(cache, keep):
    """Remove resolved flow states, preserving the exact survivor order."""
    for key, values in cache.key_value_memory_dict.items():
        cache.key_value_memory_dict[key] = tuple(value.index_select(0, keep) for value in values)


def stream_batch(model, pairs, config, device, *, threshold=None, record=False, amp=False):
    """Execute real SSO until each native first decision; never use prediction caches."""
    wtcm = WTCMConfig(**config['wtcm'])
    cache = SimpleNamespace(key_value_memory_dict={})
    history = torch.zeros((len(pairs), 1, config['embed_dim']), device=device)
    current_ids = np.arange(len(pairs))
    predictions = np.full(len(pairs), -1, dtype=np.int64)
    costs = np.zeros(len(pairs), dtype=np.int64)
    endings = np.zeros(len(pairs), dtype=bool)
    records = [[] for _ in pairs] if record else None
    scheduler = batch_observations(pairs, wtcm)
    frame = next(scheduler, None)
    while frame is not None:
        if not np.array_equal(frame.indices, current_ids):
            locations = {int(index): i for i, index in enumerate(current_ids)}
            keep = torch.tensor([locations[int(i)] for i in frame.indices], device=device)
            history = history.index_select(0, keep)
            select_cache(cache, keep)
        current_ids = frame.indices
        if len(np.unique(frame.positions)) != 1 or len(np.unique(frame.commit)) != 1:
            raise RuntimeError('SSO batch has inconsistent positions or state commit flags')
        values = np.log1p(frame.features) if wtcm.log_transform else frame.features
        inputs = torch.from_numpy(values.astype(np.float32))[:, None].to(device)
        with torch.autocast(device_type='cuda', enabled=amp):
            logits, following = model.forward_step(inputs, cache, history,
                                                    int(frame.positions[0]), bool(frame.commit[0]))
        if frame.commit[0]:
            history = following
        logits = logits.reshape(len(frame.indices), -1)
        score, prediction = torch.softmax(logits.float(), -1).max(-1)
        # CPU predictions and decisions belong inside the timed pipeline.
        scores, labels = score.cpu().numpy(), prediction.cpu().numpy()
        if record:
            for j, index in enumerate(frame.indices):
                if frame.packets[j]:
                    records[int(index)].append((int(labels[j]), float(scores[j]), int(frame.packets[j]),
                                                bool(frame.terminal[j]), logits[j].detach().float().cpu()))
        stops = frame.terminal.copy()
        if threshold is not None:
            stops |= (frame.packets > 0) & (scores >= threshold)
        ids = frame.indices[stops]
        predictions[ids], costs[ids], endings[ids] = labels[stops], frame.packets[stops], frame.terminal[stops]
        survivors = frame.indices[~stops]
        try:
            frame = scheduler.send(survivors)
        except StopIteration:
            frame = None
    if np.any(predictions < 0):
        raise RuntimeError('Some flows did not produce a terminal or early prediction')
    return predictions, costs, endings, records


@torch.no_grad()
def verify_batch(full, stream, data, config, device):
    """Real network checks: full / single / batched, partial windows and removals."""
    pairs = [data.pairs(int(i)) for i in data.indices[:3]]
    # Deliberately unequal lengths exercise early terminal state removal.
    pairs = [row[:min(len(row), limit)] for row, limit in zip(pairs, (50, 100, 200))]
    report = []
    for amp in (False, True):
        _, _, _, batched = stream_batch(stream, pairs, config, device, record=True, amp=amp)
        for i, row in enumerate(pairs):
            single = run_stream(stream, row, config, device)
            if len(single) != len(batched[i]):
                raise RuntimeError('Batched and single-stream decision checkpoints disagree')
            differences = []
            for left, right in zip(single, batched[i]):
                if left[2:4] != right[2:4]:
                    raise RuntimeError('Batched packet cost or terminal marker differs')
                tolerance = 3e-2 if amp else 5e-3
                if not torch.allclose(left[-1].float().cpu(), right[-1], rtol=tolerance, atol=tolerance):
                    raise RuntimeError('Batched/single SSO logits differ; no formal evaluation performed')
                differences.append(float(torch.max(torch.abs(left[-1].float().cpu()-right[-1]))))
            matrix, last = count_matrix(row, WTCMConfig(**config['wtcm']))
            if config['wtcm']['log_transform']:
                matrix = np.log1p(matrix)
            full_logits = full(torch.from_numpy(matrix.astype(np.float32))[None,None].to(device),
                               torch.tensor([last], device=device)).flatten().float().cpu()
            if not torch.allclose(full_logits, batched[i][-1][-1], rtol=tolerance, atol=tolerance):
                raise RuntimeError('Batched SSO/full-model logits differ; no formal evaluation performed')
            report.append(dict(flow=i, packets=len(row), precision='amp' if amp else 'fp32',
                               max_single_batch_logit_difference=max(differences)))
        # Force the first available score crossing; exercises removal by stopping.
        early, costs, _, _ = stream_batch(stream, pairs, config, device, threshold=0., amp=amp)
        for i, values in enumerate(batched):
            if early[i] != values[0][0] or costs[i] != values[0][2]:
                raise RuntimeError('Early-stop batch does not match first cached decision')
    return report


@torch.no_grad()
def collect(args):
    device, config, full, stream, metadata = load_models(args)
    validation = PreparedDataset(args.data, 'model_val', WTCMConfig(**config['wtcm']))
    parity = verify_batch(full, stream, validation, config, device)
    output = Path(args.output)
    output.mkdir(parents=True)
    write_json(output/'streaming_parity.json', parity)
    write_json(output/'collection_configuration.json', metadata)
    data = PreparedDataset(args.data, 'test', WTCMConfig(**config['wtcm']))
    flows = []
    for start in tqdm(range(0, len(data), args.batch_size), desc='CountMamba test SSO'):
        ids = data.indices[start:start+args.batch_size]
        rows = [data.pairs(int(i)) for i in ids]
        _, _, _, outputs = stream_batch(stream, rows, config, device, record=True)
        for sample_id, steps in zip(ids, outputs):
            flows.append(FlowOutput(int(sample_id), int(data.y[sample_id]),
                                    np.array([s[0] for s in steps]), np.array([s[1] for s in steps]),
                                    np.array([s[2] for s in steps])))
    save_outputs(output/'test.npz', flows)


@torch.no_grad()
def prefix(args):
    device, config, full, stream, metadata = load_models(args)
    wtcm = WTCMConfig(**config['wtcm'])
    data = PreparedDataset(args.data, 'test', wtcm)
    predictions = {c: [] for c in CHECKPOINTS}
    costs = {c: [] for c in CHECKPOINTS}
    terminals = {c: [] for c in CHECKPOINTS}
    for start in tqdm(range(0, len(data), args.batch_size), desc='CountMamba exact packet prefixes'):
        ids = data.indices[start:start+args.batch_size]
        pairs = [data.pairs(int(i)) for i in ids]
        for checkpoint in CHECKPOINTS:
            prefix_pairs = [row[:checkpoint] for row in pairs]
            built = [count_matrix(row, wtcm) for row in prefix_pairs]
            values = np.stack([v for v, _ in built])
            if wtcm.log_transform:
                values = np.log1p(values)
            tensor = torch.from_numpy(values.astype(np.float32))[:, None].to(device)
            last = torch.tensor([i for _, i in built], device=device)
            predictions[checkpoint].extend(full(tensor, last).argmax(-1).cpu().tolist())
            costs[checkpoint].extend(len(row) for row in prefix_pairs)
            terminals[checkpoint].extend(len(row) <= checkpoint for row in pairs)
    output = Path(args.output)
    output.mkdir(parents=True)
    labels = np.asarray(data.y[data.indices])
    rows, decisions = [], []
    for checkpoint in CHECKPOINTS:
        metrics = decision_metrics(labels, predictions[checkpoint], costs[checkpoint],
                                   num_classes=config['num_classes'], scenario=config['scenario'],
                                   terminal=terminals[checkpoint])
        rows.append(dict(checkpoint=checkpoint, **metrics))
        decisions.extend(dict(checkpoint=checkpoint, sample_id=int(i), label=int(y), prediction=int(p),
                              packets=int(n), terminal=bool(t)) for i,y,p,n,t in zip(
                                  data.indices, labels, predictions[checkpoint], costs[checkpoint], terminals[checkpoint]))
    write_json(output/'prefix_results.json', dict(metadata=metadata, checkpoints=list(CHECKPOINTS), metrics=rows,
                                                precision='fp32', policy='forced classification at exact packet prefix'))
    write_rows(output/'prefix_metrics.csv', rows)
    write_rows(output/'prefix_decisions.csv', decisions)


@torch.inference_mode()
def timing(args):
    configure_compute(torch)
    device, config, full, stream, metadata = load_models(args)
    if config['data_manifest']['dataset'] != 'CW':
        raise ValueError('Table13 timing uses CW only')
    wtcm = WTCMConfig(**config['wtcm'])
    validation = PreparedDataset(args.data, 'model_val', wtcm)
    parity = verify_batch(full, stream, validation, config, device)
    data = PreparedDataset(args.data, 'test', wtcm)
    # Match the existing timing scope: in-memory raw traces -> CPU labels.
    # Disk reads and weights are not charged; decoding is redone in every pass.
    raw = data.X[data.indices]
    labels = np.asarray(data.y[data.indices])
    amp = amp_enabled(args.precision, device.type)
    thresholds = args.thresholds
    if not thresholds or not all(np.isfinite(t) and 0 <= t <= 1 for t in thresholds):
        raise ValueError('native thresholds must be finite probabilities in [0, 1]')
    def predict(threshold):
        predictions, costs = [], []
        for start in tqdm(range(0, len(raw), args.batch_size), desc='CountMamba replay', mininterval=2.):
            pairs = [validate_pairs(row[:config['packet_limit']]) for row in raw[start:start+args.batch_size]]
            p, n, _, _ = stream_batch(stream, pairs, config, device, threshold=threshold, amp=amp)
            predictions.extend(p)
            costs.extend(n)
        return np.asarray(predictions), np.asarray(costs)
    output = Path(args.output)
    output.mkdir(parents=True)
    write_json(output/'streaming_parity.json', parity)
    rows, details = [], []
    for threshold in thresholds:
        print(f'Timing native threshold={threshold}: warmups={args.warmups}, repeats={args.repeats}', flush=True)
        measured = measure_passes(lambda: predict(threshold), lambda: torch.cuda.synchronize(device),
                                  time.perf_counter, warmups=args.warmups, repeats=args.repeats,
                                  on_repeat=lambda i, seconds: print(f'  repeat {i}: {seconds:.3f}s', flush=True))
        metrics = decision_metrics(labels, measured.pop('predictions'), measured.pop('packets'),
                                   num_classes=config['num_classes'])
        measured.update(mean_total_seconds=measured['mean_seconds'],
                        std_total_seconds=measured['std_seconds'],
                        total_seconds_per_repeat=measured['seconds'],
                        throughput_flows_per_second=len(raw) / measured['mean_seconds'])
        details.append(dict(threshold=threshold, **measured, **metrics))
        rows.append(dict(threshold=threshold, mean_seconds=measured['mean_seconds'],
                         std_seconds=measured['std_seconds'], precision=args.precision,
                         batch_size=args.batch_size,
                         throughput_flows_per_second=measured['throughput_flows_per_second'], **metrics))
        print(rows[-1], flush=True)
    metadata.update(precision=args.precision, warmups=args.warmups, repeats=args.repeats,
                    timing_scope='in-memory raw pairs -> decode -> WTCM increments -> transfer -> SSO -> native first decision -> CPU labels',
                    excluded='disk/model loading, packet-arrival waiting, metrics and result serialization',
                    test_count=len(raw), test_samples=len(raw), batch_size=args.batch_size,
                    test_index_fingerprint=hashlib.sha256(json.dumps(
                        data.indices.tolist(), separators=(',', ':')).encode()).hexdigest(),
                    hardware=runtime_environment(torch, device),
                    thresholds=list(thresholds), policy='native confidence stopping',
                    protocol='native_dynamic_end_to_end')
    write_json(output/'timing_results.json', dict(metadata=metadata, results=details))
    write_rows(output/'timing_metrics.csv', rows)
