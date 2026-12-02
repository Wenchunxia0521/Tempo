"""Prepared-data and native result helpers for CountMamba.paper."""
import csv
import json
from pathlib import Path
import zipfile

import numpy as np
from numpy.lib import format as npformat

from .experiment_core import FlowOutput, outcome_matrix, validate_pairs



def prepare_native_partitions(raw_source, output, *, fixed, reference_labels,
                              packet_limit, dataset, scenario):
    """Write CountMamba inputs without changing the paper's fixed partitions."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Will not overwrite prepared data: {output}')
    if not isinstance(packet_limit, (int, np.integer)) or packet_limit < 1:
        raise ValueError('packet limit must be a positive integer')
    if scenario not in ('closed-world', 'open-world'):
        raise ValueError('scenario must be closed-world or open-world')
    values = None
    folder = Path(raw_source)
    descriptions = {}
    for name in ('train', 'valid', 'test'):
        with zipfile.ZipFile(folder/(name+'.npz')) as archive:
            labels = np.load(archive.open('y.npy'), allow_pickle=False)
            with archive.open('X.npy') as stream:
                shape, fortran, dtype = _npy_header(stream)
        if (len(shape) != 3 or shape[2] != 2 or not shape[0] or not shape[1]
                or fortran or dtype.kind not in 'fi'
                or labels.shape != (shape[0],) or labels.dtype.kind not in 'iu'):
            raise ValueError('official data must contain numeric N x packets x 2 observations and integer labels')
        descriptions[name] = dict(shape=shape, dtype=dtype, labels=labels)
    all_labels = np.concatenate([descriptions[name]['labels'] for name in ('train', 'valid', 'test')])
    classes = np.unique(all_labels)
    if not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError('official class labels must be consecutive from zero')
    if scenario == 'open-world' and len(classes) != 96:
        raise ValueError('native open-world CountMamba requires 95 monitored classes and label 95')
    for name, description in descriptions.items():
        if not np.array_equal(np.unique(description['labels']), classes):
            raise ValueError(f'official {name} partition must contain every class')

    train_count = descriptions['train']['shape'][0]
    valid_count = descriptions['valid']['shape'][0]
    if not np.array_equal(all_labels, reference_labels):
        raise ValueError('CountMamba author pairs and common signed data have different row labels')
    from mywf.native_protocol import canonical_splits
    parts = canonical_splits(fixed, all_labels, scenario=scenario)
    if not (np.array_equal(parts['train'], np.arange(train_count))
            and np.array_equal(parts['test'], np.arange(train_count + valid_count, len(all_labels)))):
        raise ValueError('Shared train and test IDs must keep the upstream partitions')
    seed = int(fixed['seed'])
    length = min(packet_limit, max(d['shape'][1] for d in descriptions.values()))
    dtype = np.result_type(*[d['dtype'] for d in descriptions.values()])
    output.mkdir(parents=True)
    try:
        values = npformat.open_memmap(output/'X.npy', mode='w+', dtype=dtype,
                                     shape=(len(all_labels), length, 2))
        with (output/'partition_rows.csv').open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['sample_id', 'original_partition', 'original_row'])
            writer.writeheader()
            offset = 0
            for name, description in descriptions.items():
                shape = description['shape']
                row_bytes = shape[1] * 2 * description['dtype'].itemsize
                with zipfile.ZipFile(folder/(name+'.npz')) as archive:
                    with archive.open('X.npy') as source:
                        _npy_header(source)
                        for index in range(shape[0]):
                            raw = np.frombuffer(source.read(row_bytes), dtype=description['dtype']).reshape(shape[1:])
                            limit = min(length, len(raw))
                            validate_pairs(raw[:limit])
                            values[offset + index] = 0
                            values[offset + index, :limit] = raw[:limit]
                            writer.writerow(dict(sample_id=offset + index, original_partition=name, original_row=index))
                offset += shape[0]
                values.flush()
                print(f'Prepared official {name}: {offset}/{len(all_labels)} flows', flush=True)
        np.save(output/'y.npy', all_labels, allow_pickle=False)
        np.savez(output/'splits.npz', **{name+'_idx': ids for name, ids in parts.items()},
                 seed=np.asarray(seed, dtype=np.int64))
        manifest = {
            'dataset': dataset, 'source': str(Path(raw_source).resolve()),
            'data_protocol': 'unified', 'comparison_scope': 'shared_author_dataset',
            'partition_policy': 'author train/test unchanged; stratified half-valid model_val/calibration',
            'original_partition_counts': {name: int(d['shape'][0]) for name, d in descriptions.items()},
            'source_layout': 'timestamps_and_signed_lengths', 'dtype': str(dtype),
            'shape': [len(all_labels), length, 2], 'cell_bytes': None,
            'num_classes': len(classes), 'packet_limit': packet_limit, 'scenario': scenario,
            'seed': int(seed), 'sample_id_namespace': 'concatenated author train/valid/test rows',
            'split_counts': {name: len(ids) for name, ids in parts.items()},
            'input_note': 'Author packet times and signed sizes retained in the shared row order.',
        }
        write_json(output/'data_manifest.json', manifest)
        return manifest
    finally:
        if values is not None:
            values._mmap.close()


def _npy_header(stream):
    version = npformat.read_magic(stream)
    reader = npformat.read_array_header_1_0 if version == (1, 0) else npformat.read_array_header_2_0
    return reader(stream)


def write_json(path, value):
    path = Path(path)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def validate_prepared_identity(configuration, manifest):
    """Reject mixing independent official and shared-paper data for a model."""
    recorded = configuration.get('data_manifest')
    if recorded is None:
        return  # Existing checkpoints predate the optional provenance record.
    for key in ('dataset', 'data_protocol', 'comparison_scope', 'partition_policy',
                'original_partition_counts', 'shape', 'seed'):
        if recorded.get(key) != manifest.get(key):
            raise ValueError(f'collection data provenance differs from training: {key}')


def save_outputs(path, flows):
    if not flows or len({f.sample_id for f in flows}) != len(flows):
        raise ValueError('output cache needs nonempty unique flow identifiers')
    path = Path(path)
    offsets = np.cumsum([0] + [len(f.scores) for f in flows], dtype=np.int64)
    with path.open('xb') as stream:
        np.savez_compressed(stream, sample_ids=np.array([f.sample_id for f in flows], dtype=np.int64),
                            labels=np.array([f.label for f in flows], dtype=np.int64), offsets=offsets,
                            predictions=np.concatenate([f.predictions for f in flows]),
                            scores=np.concatenate([f.scores for f in flows]),
                            packets=np.concatenate([f.packets for f in flows]))


def load_outputs(path):
    with np.load(path, allow_pickle=False) as archive:
        ids, labels, offsets = archive['sample_ids'], archive['labels'], archive['offsets']
        predictions, scores, packets = archive['predictions'], archive['scores'], archive['packets']
        if len(set(ids.tolist())) != len(ids) or labels.shape != ids.shape or offsets.shape != (len(ids)+1,):
            raise ValueError('invalid output cache identifiers or offsets')
        if offsets[0] != 0 or np.any(np.diff(offsets) < 1) or offsets[-1] != len(scores) or len(predictions) != len(scores) or len(packets) != len(scores):
            raise ValueError('invalid ragged output cache')
        return [FlowOutput(int(ids[i]), int(labels[i]), predictions[offsets[i]:offsets[i+1]],
                           scores[offsets[i]:offsets[i+1]], packets[offsets[i]:offsets[i+1]]) for i in range(len(ids))]


def native_metrics(flows, threshold, *, scenario='closed-world', base_ratio=5.0):
    outcomes = outcome_matrix(flows, [threshold])
    labels = np.array([f.label for f in flows])
    predictions, packets = outcomes.predictions[0], outcomes.packets[0]
    if scenario == 'open-world':
        from mywf.native_protocol import openworld_decision_metrics
        # The last cached output is the actual terminal partial step. Earlier
        # steps may have equal packet counts, so costs cannot detect endpoints.
        terminal = np.array([threshold is None or not np.any(f.scores[:-1] >= threshold) for f in flows])
        return openworld_decision_metrics(labels, predictions, packets, terminal=terminal,
                                          num_monitored=95, base_ratio=base_ratio)
    if scenario != 'closed-world':
        raise ValueError('unknown scenario')
    classes = np.union1d(labels, predictions)
    tp = np.array([np.sum((labels == c) & (predictions == c)) for c in classes])
    predicted = np.array([np.sum(predictions == c) for c in classes])
    actual = np.array([np.sum(labels == c) for c in classes])
    divide = lambda n, d: np.divide(n, d, out=np.zeros(len(d), dtype=float), where=d > 0)
    return dict(accuracy=float(np.mean(labels == predictions)), macro_f1=float(divide(2*tp, predicted+actual).mean()),
                macro_precision=float(divide(tp, predicted).mean()), macro_recall=float(divide(tp, actual).mean()),
                mean_packets=float(packets.mean()), p90_packets=float(np.quantile(packets, .9)), count=len(flows))


def write_native_results(output, result, *, test=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'native_results.json', result)
    for name, rows in [('threshold_sweep', result['threshold_sweep']), ('endpoint', [result['endpoint']])]:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (output/(name+'.csv')).open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    if test is not None:
        for name, rules in [('threshold_sweep', result['threshold_sweep']),
                            ('endpoint', [dict(threshold=None)])]:
            with (output/('decisions_'+name+'.csv')).open('x', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=['threshold', 'sample_id',
                    'label', 'prediction', 'max_softmax', 'packets', 'terminal', 'correct'])
                writer.writeheader()
                for rule in rules:
                    threshold = rule['threshold']
                    for flow in test:
                        crossings = np.flatnonzero(flow.scores[:-1] >= threshold) if threshold is not None else []
                        step = int(crossings[0]) if len(crossings) else len(flow.scores)-1
                        writer.writerow(dict(threshold=threshold, sample_id=flow.sample_id, label=flow.label,
                            prediction=int(flow.predictions[step]), max_softmax=float(flow.scores[step]),
                            packets=int(flow.packets[step]), terminal=step == len(flow.scores)-1,
                            correct=bool(flow.predictions[step] == flow.label)))
