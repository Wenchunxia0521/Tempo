"""Paired empirical-mean vs UCB selection of a fixed StopHead rule family."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from mywf.data import NormalizationStats, load_cw_data, load_splits
from mywf.features import feature_spec
from mywf.model import StreamingModel
from mywf.risk_audit import audit_risk_partitions, candidate_outcome_arrays, generate_repeated_partitions
from mywf.threshold_policy import apply_score_threshold_policy
from mywf.train import OnlineDataset, collect_outputs, make_loader
from mywf.utils import atomic_output_directory, canonical_json_sha256, seed_everything, sha256_file, write_json


METHODS = ('empirical_mean', 'risk_ucb')


def _write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_selection_comparison(
    *, run_dir: str | Path, output_dir: str | Path, device: str | torch.device,
    epsilons=(.01, .02, .03, .05, .10), calibration_fractions=(1., .5, .25),
    repeats: int = 200, confidence: float = .95, seed: int = 2026,
    batch_size: int = 16, num_workers: int = 2, source: str | Path | None = None,
) -> Path:
    """Infer once; both selectors share outputs, candidates and every partition.

    Repeated partitions pool original calibration/test roles for an auxiliary
    audit only. The original-role comparison is reported separately.
    """
    budgets = tuple(float(value) for value in epsilons)
    fractions = tuple(float(value) for value in calibration_fractions)
    if not budgets or any(not np.isfinite(v) or not 0 <= v <= 1 for v in budgets):
        raise ValueError('epsilons must be nonempty finite budgets in [0, 1]')
    if not fractions or any(not np.isfinite(v) or not 0 < v <= 1 for v in fractions):
        raise ValueError('calibration_fractions must be nonempty fractions in (0, 1]')
    if len(set(budgets)) != len(budgets) or len(set(fractions)) != len(fractions):
        raise ValueError('budgets and calibration fractions must not contain duplicates')
    if repeats < 1 or not 0 < confidence < 1 or batch_size < 1 or num_workers < 0:
        raise ValueError('invalid repeats, confidence, batch_size or num_workers')
    base, output = Path(run_dir), Path(output_dir)
    if output.exists():
        raise FileExistsError(f'Output exists: {output}')
    config = json.loads((base / 'config.json').read_text(encoding='utf-8'))
    frozen_contract = (json.loads((base / 'data_contract.json').read_text(encoding='utf-8'))
                       if (base / 'data_contract.json').is_file() else {})
    source_path = Path(source) if source is not None else Path(config['source_path'])
    if not source_path.is_file() and source is None and frozen_contract.get('source_path'):
        source_path = Path(frozen_contract['source_path'])
    source_digest = sha256_file(source_path)
    expected_digest = frozen_contract.get('source_sha256')
    if expected_digest is not None and source_digest != expected_digest:
        raise ValueError('source SHA-256 does not match the frozen training data contract')
    if (base / 'known_unknown_splits.npz').is_file():
        raise ValueError('The paper threshold-selection comparison uses CW only')
    X, y = load_cw_data(source_path)
    splits = load_splits(base / 'splits.npz', y)
    calibration_idx, test_idx = splits.calibration_idx, splits.test_idx
    spec = feature_spec(X, expected=config.get('feature_type'))
    normalization = NormalizationStats.load(base / 'normalization.npz')
    if normalization.split_fingerprint != splits.fingerprint():
        raise ValueError('normalization does not match frozen splits')
    sizes = tuple(int(len(calibration_idx) * fraction) for fraction in fractions)
    if any(size < 2 for size in sizes):
        raise ValueError('each calibration fraction must retain at least two samples')
    model_val = json.loads((base / 'model_val_metrics.json').read_text(encoding='utf-8'))
    thresholds = tuple(float(value) for value in model_val['threshold_candidates'])
    if not thresholds or any(not np.isfinite(v) or not 0 <= v <= 1 for v in thresholds):
        raise ValueError('saved model_val candidates must be nonempty finite probabilities')
    seed_everything(int(config['seed']))
    dev = torch.device(device)
    model = StreamingModel(
        num_classes=int(config['num_classes']), input_channels=len(normalization.taf_mean),
        hidden_size=int(config.get('hidden_size', 256)), dropout=float(config.get('dropout', .2)),
        stop_input_mode=config.get('stop_input_mode', 'hidden_uncertainty'),
    ).to(dev)
    checkpoint_path = base / 'best_model.pt'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    pool_idx = np.concatenate((calibration_idx, test_idx)).astype(np.int64)
    dataset = OnlineDataset(X, y, pool_idx, normalization)
    loader = make_loader(dataset, batch_size, False, num_workers, int(config['seed']))
    print('Collecting frozen StopHead outputs once for all budgets and both selectors...', flush=True)
    outputs = collect_outputs(model, loader, dev)
    if not np.array_equal(outputs.row_ids, pool_idx):
        raise ValueError('collected row IDs do not match frozen calibration/test roles')
    errors, packets, end_errors, end_packets = candidate_outcome_arrays(outputs, thresholds)
    arguments = dict(candidate_thresholds=thresholds, candidate_errors=errors,
                     candidate_packets=packets, flow_end_errors=end_errors,
                     flow_end_packets=end_packets, confidence=confidence)
    original_partition = ((np.arange(len(calibration_idx)), np.arange(len(calibration_idx), len(pool_idx))),)
    original_rows, repeated_rows, summaries = [], [], []
    # Each fraction uses one seeded partition sequence, reused for every method/budget.
    partition_sets = [generate_repeated_partitions(sample_count=len(pool_idx), calibration_size=size,
                      repeats=repeats, seed=seed) for size in sizes]
    for budget in budgets:
        for method in METHODS:
            selected, _ = audit_risk_partitions(**arguments, partitions=original_partition,
                epsilon=budget, selection_method=method)
            row = {'epsilon': budget, **selected[0]}
            decision = apply_score_threshold_policy(outputs, outputs.stop_scores, row['selected_threshold'])
            test_pos = original_partition[0][1]
            row['test_macro_f1'] = float(f1_score(outputs.labels[test_pos], decision.predictions[test_pos],
                                                average='macro', zero_division=0))
            original_rows.append(row)
        for fraction, partitions in zip(fractions, partition_sets):
            method_rows = {}
            for method in METHODS:
                rows, summary = audit_risk_partitions(**arguments, partitions=partitions,
                    epsilon=budget, selection_method=method)
                for row, (calibration, test) in zip(rows, partitions):
                    row.update(epsilon=budget, calibration_fraction=fraction,
                        calibration_index_fingerprint=canonical_json_sha256(pool_idx[calibration].tolist()),
                        test_index_fingerprint=canonical_json_sha256(pool_idx[test].tolist()))
                method_rows[method] = rows
                # Shared finite-pool repetitions are descriptive, not binomial trials.
                summary = {k: v for k, v in summary.items() if not k.startswith('violation_frequency_wilson95_')}
                summaries.append(dict(calibration_fraction=fraction,
                    calibration_samples_per_repeat=len(partitions[0][0]),
                    test_samples_per_repeat=len(partitions[0][1]), **summary))
            for index in range(repeats):
                repeated_rows.extend(method_rows[method][index] for method in METHODS)
            print(f'budget={budget:g}, calibration fraction={fraction:g}: paired audit done', flush=True)
    contract = dict(source_run=str(base.resolve()), source_path=str(source_path.resolve()),
        checkpoint_sha256=sha256_file(checkpoint_path), source_sha256=source_digest,
        normalization_fingerprint=normalization.digest(), split_fingerprint=splits.fingerprint(),
        candidate_source='saved model_val threshold_candidates', candidate_thresholds=list(thresholds),
        candidate_fingerprint=canonical_json_sha256(list(thresholds)),
        selection_methods=list(METHODS), epsilons=list(budgets), confidence=confidence,
        calibration_fractions=list(fractions), repeats=repeats, partition_seed=seed,
        model_seed=int(config['seed']), model_retrained=False, model_inference_passes=1,
        metric_scope='closed_world_stophead',
        feature_type=spec['feature_type'], pooled_roles=['calibration','test'],
        original_calibration_samples=len(calibration_idx), original_test_samples=len(test_idx),
        within_repeat_roles_disjoint=True, paired_partitions=True,
        model_val_rows_in_resampling_pool=False,
        repeated_audit='auxiliary repartition of frozen calibration/test pool; no training or policy tuning',
        frequency_interpretation='descriptive evaluation-set budget exceedance; overlapping repeats are not independent trials',
        tie_break='lowest calibration packets, highest calibration accuracy, highest threshold, candidate index',
        fallback='FlowEnd if no early candidate qualifies')
    with atomic_output_directory(output) as staging:
        _write_csv(staging / 'selection_original_split.csv', original_rows)
        _write_csv(staging / 'selection_repeats.csv', repeated_rows)
        _write_csv(staging / 'selection_summary.csv', summaries)
        write_json(staging / 'selection_summary.json', summaries)
        write_json(staging / 'selection_comparison_contract.json', contract)
        np.savez_compressed(staging / 'selection_outcomes.npz', row_ids=pool_idx, labels=outputs.labels,
            candidate_thresholds=np.array(thresholds), candidate_errors=errors.astype(np.uint8),
            candidate_packets=packets.astype(np.int32), flow_end_errors=end_errors.astype(np.uint8),
            flow_end_packets=end_packets.astype(np.int32),
            original_calibration_positions=original_partition[0][0], original_test_positions=original_partition[0][1])
    return output
