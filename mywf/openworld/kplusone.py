"""Open-world classification and calibrated stopping with an extra class.

Class 95 is trained like every monitored class. It is mapped to public label
-1 only after decisions have been finalized, never inside the stopping logic.
"""
from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from tqdm import tqdm

from mywf.data import FlowSplits, NormalizationStats, PACKET_CHECKPOINTS, load_splits
from mywf.model import StreamingModel
from mywf.openworld.data import (
    KNOWN_CLASS_COUNT, combined_indices,
    effective_ow_num_workers, load_openworld_splits, load_ow_data,
    map_unknown_label, openworld_splits_for_source, save_openworld_splits,
    verify_source_sha256,
)
from mywf.openworld.metrics import openworld_metrics, resolve_openworld_evaluation
from mywf.unified_data import tempo_pair_source
from mywf.replay import ReplayOutput, _acquisition_metrics, replay_batch
from mywf.train import (
    OnlineDataset, calibrate_policy, collect_outputs, make_loader, train_and_calibrate,
)
from mywf.utils import (
    DEFAULT_SEED, atomic_output_directory, collect_environment, seed_everything,
    sha256_file, write_json,
)


KPLUSONE_DEFAULTS = {
    "source_path": tempo_pair_source("OW"),
    "num_classes": KNOWN_CLASS_COUNT + 1,
    "openworld_mode": "kplusone",
    "feature_type": "wtcm",
    "seed": DEFAULT_SEED,
    "hidden_size": 256,
    "dropout": 0.2,
    "stop_input_mode": "hidden_uncertainty",
    "batch_size": 128,
    "num_workers": 4,
    "epochs": 15,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "grad_clip": 1.0,
    "patience": 8,
    "alpha_aux": 0.5,
    "lambda_early": 0.5,
    "expected_ce_weight": 1.0,
    "max_accuracy_drop": 0.05,
    "confidence": 0.95,
    "max_candidates": 101,
}
CALIBRATION_GROUP = 'monitored_and_unmonitored'


def validate_kplusone_config(config: dict) -> dict:
    result = {**KPLUSONE_DEFAULTS, **config}
    if result['num_classes'] != KNOWN_CLASS_COUNT + 1:
        raise ValueError('K+1 requires exactly 96 classes')
    if result['openworld_mode'] != 'kplusone':
        raise ValueError('Not a K+1 open-world configuration')
    budget = float(result['max_accuracy_drop'])
    if not math.isfinite(budget) or not 0 <= budget <= 1:
        raise ValueError('max_accuracy_drop budget must be finite and in [0, 1]')
    confidence = float(result['confidence'])
    if not math.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError('confidence must be finite and in (0, 1)')
    for key in ('epochs', 'batch_size', 'patience', 'max_candidates'):
        if int(result[key]) < 1:
            raise ValueError(f'{key} must be positive')
    result['num_workers'] = effective_ow_num_workers(result['num_workers'])
    result['source_path'] = str(result['source_path'])
    return result


def _flat_splits(grouped) -> FlowSplits:
    return FlowSplits(**{role + '_idx': combined_indices(grouped, role)
                         for role in ('train', 'model_val', 'calibration', 'test')},
                      seed=grouped.seed)


def _write_calibration(root: Path, calibration, config: dict) -> None:
    with (root / 'risk_calibration.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(calibration.rows[0]))
        writer.writeheader()
        writer.writerows(calibration.rows)
    write_json(root / 'stop_policy.json', {
        'mode': 'threshold' if calibration.threshold is not None else 'full_flow_only',
        'threshold': calibration.threshold,
        'max_accuracy_drop': float(config['max_accuracy_drop']),
        'confidence': float(config['confidence']),
        'calibration_group': CALIBRATION_GROUP,
    })


def train_and_calibrate_kplusone(config: dict, output_dir, device) -> Path:
    """Train all 96 labels jointly and calibrate on mixed held-out flows."""
    cfg = validate_kplusone_config(config)
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(f'Output exists: {destination}')
    source = Path(cfg['source_path'])
    X, y = load_ow_data(source)
    grouped = openworld_splits_for_source(source, y, int(cfg['seed']))
    flat = _flat_splits(grouped)
    with atomic_output_directory(destination) as staging:
        trained = train_and_calibrate(cfg, staging / '_training', device,
                                     data=(X, y), splits=flat)
        for artifact in trained.iterdir():
            artifact.rename(staging / artifact.name)
        trained.rmdir()
        save_openworld_splits(staging / 'known_unknown_splits.npz', grouped)
        policy = json.loads((staging / 'stop_policy.json').read_text(encoding='utf-8'))
        policy['calibration_group'] = CALIBRATION_GROUP
        write_json(staging / 'stop_policy.json', policy)
        contract = json.loads((staging / 'data_contract.json').read_text(encoding='utf-8'))
        contract.update({
            'openworld_mode': 'kplusone', 'split_fingerprint': grouped.fingerprint(),
            'training_split_fingerprint': flat.fingerprint(),
            'source_sha256': sha256_file(source),
            'calibration_group': CALIBRATION_GROUP,
            'calibration_samples': len(flat.calibration_idx),
            'training_samples': len(flat.train_idx),
        })
        write_json(staging / 'data_contract.json', contract)
    return destination


def _load_run_inputs(run_dir):
    root = Path(run_dir)
    config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
    if config.get('openworld_mode') != 'kplusone':
        raise ValueError('This operation requires a trained K+1 run')
    config = validate_kplusone_config(config)
    contract = json.loads((root / 'data_contract.json').read_text(encoding='utf-8'))
    source = Path(config['source_path'])
    if not source.is_file():
        source = Path(contract['source_path'])
    verify_source_sha256(source, contract['source_sha256'])
    config['source_path'] = str(source)
    X, y = load_ow_data(source)
    grouped = load_openworld_splits(root / 'known_unknown_splits.npz', y)
    flat = load_splits(root / 'splits.npz', y)
    if flat.fingerprint() != _flat_splits(grouped).fingerprint():
        raise ValueError('K+1 flat and grouped splits do not match')
    norm = NormalizationStats.load(root / 'normalization.npz')
    if norm.split_fingerprint != flat.fingerprint():
        raise ValueError('K+1 normalization does not match training splits')
    return root, config, contract, X, y, grouped, flat, norm


def _load_model(root, config, norm, device):
    model = StreamingModel(
        num_classes=KNOWN_CLASS_COUNT + 1, input_channels=len(norm.taf_mean),
        hidden_size=int(config['hidden_size']), dropout=float(config['dropout']),
        stop_input_mode=config['stop_input_mode'],
    ).to(device)
    checkpoint = torch.load(root / 'best_model.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model.eval()


def recalibrate_kplusone_run(base_run, output_dir, max_accuracy_drop, device,
                            batch_size=128, num_workers=4) -> Path:
    """Reuse the frozen predictor and candidate set, reading calibration only."""
    budget = float(max_accuracy_drop)
    if not math.isfinite(budget) or not 0 <= budget <= 1:
        raise ValueError('max_accuracy_drop budget must be finite and in [0, 1]')
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(f'Output exists: {destination}')
    root, cfg, contract, X, y, grouped, flat, norm = _load_run_inputs(base_run)
    cfg['max_accuracy_drop'] = budget
    dev = torch.device(device)
    seed_everything(int(cfg['seed']))
    model = _load_model(root, cfg, norm, dev)
    val = json.loads((root / 'model_val_metrics.json').read_text(encoding='utf-8'))
    candidates = tuple(float(value) for value in val['threshold_candidates'])
    dataset = OnlineDataset(X, y, flat.calibration_idx, norm)
    loader = make_loader(dataset, batch_size, False,
                         effective_ow_num_workers(num_workers), int(cfg['seed']))
    outputs = collect_outputs(model, loader, dev)
    calibration = calibrate_policy(outputs, candidates, budget, float(cfg['confidence']))
    with atomic_output_directory(destination) as staging:
        for name in ('best_model.pt', 'normalization.npz', 'splits.npz',
                     'known_unknown_splits.npz', 'model_val_metrics.json'):
            shutil.copy2(root / name, staging / name)
        _write_calibration(staging, calibration, cfg)
        write_json(staging / 'config.json', cfg)
        write_json(staging / 'environment.json', collect_environment())
        write_json(staging / 'data_contract.json', {
            **contract, 'source_path': str(Path(cfg['source_path']).resolve()),
            'derived_from_run': str(root.resolve()), 'test_rows_consumed': False,
        })
        write_json(staging / 'recalibration.json', {
            'base_run': str(root.resolve()), 'max_accuracy_drop': budget,
            'calibration_samples': len(flat.calibration_idx),
            'calibration_group': CALIBRATION_GROUP,
        })
        write_json(staging / 'run_state.json', {'status': 'complete'})
    return destination


def replay_kplusone_batch(model, wtcm, auxiliary, valid_mask, observed_packets,
                         threshold) -> ReplayOutput:
    """Keep label 95 inside replay, so public -1 cannot mean unresolved."""
    result = replay_batch(model, wtcm, auxiliary, valid_mask, observed_packets, threshold)
    return ReplayOutput(
        map_unknown_label(result.fixed_preds), map_unknown_label(result.dynamic_preds),
        result.stop_indices, result.used_packets, result.stop_reasons,
    )


def replay_kplusone_on_test(run_dir, output_dir, device, batch_size=128,
                           num_workers=4, base_ratio=5.0, *,
                           evaluation_role='test') -> Path:
    """Report fixed-prefix and first-decision metrics on a saved partition."""
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(f'Output exists: {destination}')
    if not math.isfinite(base_ratio) or base_ratio < 0:
        raise ValueError('base_ratio must be finite and non-negative')
    root, cfg, contract, X, y, grouped, flat, norm = _load_run_inputs(run_dir)
    indices, role_contract = resolve_openworld_evaluation(grouped, evaluation_role)
    dev = torch.device(device)
    seed_everything(int(cfg['seed']))
    model = _load_model(root, cfg, norm, dev)
    policy = json.loads((root / 'stop_policy.json').read_text(encoding='utf-8'))
    threshold = policy['threshold']
    dataset = OnlineDataset(X, y, indices, norm)
    loader = make_loader(dataset, batch_size, False,
                         effective_ow_num_workers(num_workers), int(cfg['seed']))
    parts = {name: [] for name in ('fixed', 'predictions', 'stops', 'packets',
                                   'reasons', 'labels', 'ids', 'totals')}
    with torch.no_grad():
        for batch in tqdm(loader, desc='K+1 replay', unit='batch'):
            mask = batch['valid_mask'].to(dev)
            observed = batch['observed_packets'].to(dev)
            result = replay_kplusone_batch(
                model, batch['wtcm'].to(dev), batch['auxiliary'].to(dev),
                mask, observed, threshold,
            )
            for name, values in (
                ('fixed', result.fixed_preds), ('predictions', result.dynamic_preds),
                ('stops', result.stop_indices), ('packets', result.used_packets),
                ('reasons', result.stop_reasons),
                ('labels', map_unknown_label(batch['label'].numpy())),
                ('ids', batch['row_id'].numpy()),
                ('totals', batch['observed_packets'].numpy()[
                    np.arange(len(mask)), batch['valid_mask'].sum(dim=1).numpy() - 1]),
            ):
                parts[name].append(values)
    data = {name: np.concatenate(values) for name, values in parts.items()}
    truth, predictions = data['labels'], data['predictions']
    monitored = truth != -1
    unmonitored = ~monitored
    correct_early_rejection = unmonitored & (predictions == -1) & (data['reasons'] == 'threshold')
    flow_end = data['fixed'][:, -1]
    with atomic_output_directory(destination) as staging:
        rows = [{'step_index': step, 'checkpoint_packets': checkpoint,
                 **openworld_metrics(truth, data['fixed'][:, step], base_ratio)}
                for step, checkpoint in enumerate(PACKET_CHECKPOINTS)]
        with (staging / 'fixed_packet_metrics.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        write_json(staging / 'dynamic_metrics.json', {
            'classification': openworld_metrics(truth, predictions, base_ratio),
            'acquisition': {
                'overall': _acquisition_metrics(data['packets']),
                'known': _acquisition_metrics(data['packets'][monitored]),
                'unknown': _acquisition_metrics(data['packets'][unmonitored]),
            },
            'early_unmonitored_rejection_rate': float(correct_early_rejection.sum() / unmonitored.sum()),
            'stop_reasons': {str(name): int(count) for name, count in
                             zip(*np.unique(data['reasons'], return_counts=True))},
            'resolved_coverage': [float(np.mean(data['stops'] <= step))
                                  for step in range(len(PACKET_CHECKPOINTS))],
            'paired_risk': {
                'flow_end_accuracy': float(np.mean(flow_end == truth)),
                'net_error_increase': float(np.mean(predictions != truth) - np.mean(flow_end != truth)),
                'calibration_group': CALIBRATION_GROUP,
            },
            'policy': {'mode': 'kplusone', 'stop': policy},
        })
        with (staging / 'predictions.csv').open('w', newline='', encoding='utf-8') as handle:
            fields = ('row_id', 'true_label', 'predicted_label', 'stop_index',
                      'observed_packets', 'total_packets', 'stop_reason')
            writer = csv.writer(handle)
            writer.writerow(fields)
            writer.writerows(zip(data['ids'], truth, predictions, data['stops'],
                                 data['packets'], data['totals'], data['reasons']))
        with (staging / 'confusion_matrix.npy').open('wb') as handle:
            np.save(handle, confusion_matrix(truth, predictions, labels=[-1, *range(95)]),
                    allow_pickle=False)
        write_json(staging / 'run_contract.json', {
            'status': 'complete', 'model': 'Ours', 'openworld_mode': 'kplusone',
            'source_run': str(root.resolve()), 'source_sha256': contract['source_sha256'],
            'best_model_sha256': sha256_file(root / 'best_model.pt'),
            'stop_policy_sha256': sha256_file(root / 'stop_policy.json'),
            'split_fingerprint': grouped.fingerprint(),
            'checkpoints': list(PACKET_CHECKPOINTS), 'r_precision_base_ratio': float(base_ratio),
            'calibration_group': CALIBRATION_GROUP, **role_contract,
        })
    return destination
