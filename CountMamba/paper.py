"""Paper experiments on the four author datasets; no threshold calibration.

Run from the repository root: python -m CountMamba.paper --help.
Only train/collect/prefix/timing commands import the original CUDA networks.
"""
import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from . import experiment as data_io
from .experiment_core import validate_pairs, iter_observations

THRESHOLDS = (.10, .30, .50, .70, .80, .90, .95, .97, .99, .999)
CHECKPOINTS = (50, 100, 200, 400, 800, 1600, 3200, 6400, 10000)


def source_spec(dataset):
    from mywf.unified_data import dataset_source, source_partition_dir
    name = str(dataset).upper()
    canonical = dataset_source(name)
    return dict(dataset=name, source=source_partition_dir(name).as_posix(),
                scenario='open-world' if name == 'OW' else 'closed-world',
                canonical=canonical)


def shared_source(dataset):
    source = Path(source_spec(dataset)['canonical'])
    for required in (source, source.with_suffix('.splits.npz'), source.with_suffix('.manifest.json')):
        if not required.is_file():
            raise FileNotFoundError(required)
    return source


def prepare_paper_data(dataset, output, *, packet_limit=10000):
    """Prepare original signed packet lengths on the shared paper partitions."""
    from mywf.unified_data import fixed_split_arrays, memmap_member
    spec = source_spec(dataset)
    canonical = shared_source(dataset)
    labels = np.array(memmap_member(canonical,'y'),copy=True)
    fixed = fixed_split_arrays(canonical,labels)
    if packet_limit != memmap_member(canonical,'X').shape[1]:
        raise ValueError('Unified comparison must retain the common packet horizon')
    result = data_io.prepare_native_partitions(spec['source'],output,dataset=spec['dataset'],
                                              scenario=spec['scenario'],packet_limit=packet_limit,
                                              fixed=fixed,reference_labels=labels)
    result.update(canonical_source=str(canonical.resolve()))
    (Path(output)/'data_manifest.json').write_text(
        json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    return result


def decision_metrics(labels, predictions, packets, *, num_classes, scenario='closed-world', terminal=None):
    labels, predictions, packets = map(np.asarray, (labels, predictions, packets))
    if scenario == 'open-world':
        from mywf.native_protocol import openworld_decision_metrics
        return openworld_decision_metrics(labels, predictions, packets, terminal=terminal,
                                          num_monitored=95, base_ratio=5.)
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (labels, predictions), 1)
    actual, predicted, tp = matrix.sum(1), matrix.sum(0), np.diag(matrix)
    divide = lambda n, d: np.divide(n, d, out=np.zeros(len(d), dtype=float), where=d > 0)
    return dict(accuracy=float(np.mean(labels == predictions)),
                macro_precision=float(divide(tp, predicted).mean()),
                macro_recall=float(divide(tp, actual).mean()),
                macro_f1=float(divide(2*tp, predicted+actual).mean()),
                mean_packets=float(packets.mean()), p90_packets=float(np.quantile(packets, .9)),
                count=len(labels))


def prefix_inputs(pairs, checkpoints=CHECKPOINTS):
    data = validate_pairs(pairs)
    for checkpoint in checkpoints:
        if not isinstance(checkpoint, (int, np.integer)) or checkpoint < 1:
            raise ValueError('packet checkpoints must be positive integers')
        yield int(checkpoint), data[:checkpoint]


@dataclass
class BatchObservation:
    indices: np.ndarray
    features: np.ndarray
    positions: np.ndarray
    commit: np.ndarray
    packets: np.ndarray
    terminal: np.ndarray


def batch_observations(pairs, config):
    """Group genuine per-flow SSO updates; send local IDs to keep after a yield.

    Every trace starts at time zero. Terminal partial windows can therefore be
    queried together with their peers' complete current window. Terminal states
    are removed immediately, so committing their partial state has no successor.
    """
    streams = {i: iter(iter_observations(row, config)) for i, row in enumerate(pairs)}
    while streams:
        ids, frames = [], []
        for index, stream in streams.items():
            frame = next(stream, None)
            if frame is not None:
                ids.append(index)
                frames.append(frame)
        if not frames:
            return
        keep = yield BatchObservation(
            np.asarray(ids, dtype=np.int64), np.stack([f.features for f in frames]),
            np.asarray([f.position for f in frames]), np.asarray([f.commit for f in frames]),
            np.asarray([f.packets for f in frames]), np.asarray([f.terminal for f in frames]))
        eligible = {index for index, frame in zip(ids, frames) if not frame.terminal}
        if keep is not None:
            eligible &= set(keep)
        streams = {i: streams[i] for i in ids if i in eligible}


def measure_passes(predict, synchronize, clock, *, warmups=1, repeats=5, on_repeat=None):
    if warmups < 0 or repeats < 1:
        raise ValueError('warmups must be nonnegative and repeats positive')
    reference = None
    for _ in range(warmups):
        reference = predict()
    durations = []
    last = None
    for repeat in range(repeats):
        synchronize()
        start = clock()
        last = predict()
        synchronize()
        durations.append(clock()-start)
        if reference is not None and (not np.array_equal(last[0], reference[0])
                                      or not np.array_equal(last[1], reference[1])):
            raise ValueError('timing predictions or observation costs changed across identical passes')
        reference = last
        if on_repeat is not None:
            on_repeat(repeat + 1, durations[-1])
    return dict(seconds=durations, mean_seconds=float(np.mean(durations)),
                std_seconds=float(np.std(durations)), predictions=last[0], packets=last[1])


def test_sweep(outputs, output, thresholds=THRESHOLDS):
    outputs, output = Path(outputs), Path(output)
    if output.exists():
        raise FileExistsError(output)
    configuration = json.loads((outputs/'collection_configuration.json').read_text(encoding='utf-8'))
    scenario = configuration['scenario']
    flows = data_io.load_outputs(outputs/'test.npz')
    def evaluate(threshold):
        return {'test_'+key: value for key, value in data_io.native_metrics(flows, threshold, scenario=scenario).items()}
    report = dict(scenario=scenario, grid=list(thresholds),
                  threshold_sweep=[dict(threshold=t, **evaluate(t)) for t in thresholds],
                  endpoint=evaluate(None), selection_note='Predefined test-only sweep; no calibration or parameter selection.',
                  metadata=dict(outputs=str(outputs.resolve()), collection_configuration=configuration))
    data_io.write_native_results(output, report, test=flows)
    return report


def write_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def check_data(folder, dataset):
    folder = Path(folder)
    manifest = json.loads((folder/'data_manifest.json').read_text(encoding='utf-8'))
    canonical = shared_source(dataset)
    if manifest.get('data_protocol') != 'unified':
        raise ValueError('Unified author train/valid/test requires shared model_val/calibration; use a new output root')
    if manifest.get('dataset') != source_spec(dataset)['dataset']:
        raise ValueError('Prepared dataset does not match requested domain')
    for name in ('X.npy', 'y.npy', 'splits.npz'):
        if not (folder/name).is_file():
            raise FileNotFoundError(folder/name)
    with np.load(folder/'splits.npz', allow_pickle=False) as splits:
        from mywf.unified_data import fixed_split_arrays
        labels = np.load(folder/'y.npy',allow_pickle=False)
        fixed = fixed_split_arrays(canonical,labels)
        for role in ('train','model_val','calibration','test'):
            if not np.array_equal(splits[role+'_idx'],fixed[role+'_idx']):
                raise ValueError('CountMamba data partitions differ from unified source')
    return manifest


def ensure(args):
    """Prepare/train once; both shell runners share these artifacts."""
    spec = source_spec(args.dataset)
    root = Path(args.root)/spec['dataset'].lower()
    data, run = root/'data', root/'train'
    if not data.exists():
        prepare_paper_data(args.dataset,data)
    manifest = check_data(data, args.dataset)
    if run.exists():
        if not (run/'best_model.pt').is_file():
            raise RuntimeError(f'Incomplete training directory: {run}; do not silently restart or overwrite it')
        config = json.loads((run/'configuration.json').read_text(encoding='utf-8'))
        data_io.validate_prepared_identity(config, manifest)
        if config.get('data_manifest', {}).get('partition_policy') != manifest['partition_policy']:
            raise ValueError('Existing model uses a different validation partition')
        for name, requested in [('epochs', args.epochs), ('batch_size', args.train_batch_size), ('seed', args.seed)]:
            if config.get(name) != requested:
                raise ValueError(f'Existing training {name} differs from requested setting; use a new output root')
        print(f'Reusing complete author data and model: {root}', flush=True)
    else:
        from .experiment_runtime import train
        train(argparse.Namespace(data=data, output=run, device=args.device,
                                 epochs=args.epochs, batch_size=args.train_batch_size,
                                 seed=args.seed, workers=args.workers,
                                 embed_dim=256, depth=3, num_aug=50))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    prepare = subparsers.add_parser('prepare', help='prepare shared author partitions and original packet pairs')
    prepare.add_argument('--dataset', required=True, choices=['CW','OW','FRONT','WTF-PAD'])
    prepare.add_argument('--output', required=True)
    prepare.add_argument('--packet-limit', type=int, default=10000)
    setup = subparsers.add_parser('ensure', help='prepare/train once and reuse compatible artifacts')
    setup.add_argument('--dataset', required=True, choices=['CW','OW','FRONT','WTF-PAD'])
    setup.add_argument('--root', required=True)
    setup.add_argument('--device', default='cuda:0')
    setup.add_argument('--epochs', type=int, default=15)
    setup.add_argument('--train-batch-size', type=int, default=200)
    setup.add_argument('--seed', type=int, default=2026)
    setup.add_argument('--workers', type=int, default=4)
    check = subparsers.add_parser('check-cache', help='verify reused collection matches prepared author data')
    check.add_argument('--dataset', required=True)
    check.add_argument('--data', required=True)
    check.add_argument('--outputs', required=True)
    sweep = subparsers.add_parser('dynamic', help='ten test-only native confidence thresholds')
    sweep.add_argument('--outputs', required=True)
    sweep.add_argument('--output', required=True)
    for name in ('collect', 'prefix', 'timing'):
        command = subparsers.add_parser(name)
        command.add_argument('--data', required=True)
        command.add_argument('--run', required=True)
        command.add_argument('--output', required=True)
        command.add_argument('--device', default='cuda:0')
        command.add_argument('--batch-size', type=int, default=128)
        if name == 'timing':
            command.add_argument('--warmups', type=int, default=1)
            command.add_argument('--repeats', type=int, default=5)
            command.add_argument('--precision', choices=['amp','fp32'], default='fp32')
            command.add_argument('--thresholds', type=float, nargs='+', default=list(THRESHOLDS),
                                 help='native thresholds to time; default is the existing ten-point grid')
    args = parser.parse_args(argv)
    if args.command == 'prepare':
        prepare_paper_data(args.dataset,args.output,packet_limit=args.packet_limit)
    elif args.command == 'dynamic':
        report = test_sweep(args.outputs, args.output)
        print(json.dumps(report['threshold_sweep'], indent=2))
    elif args.command == 'ensure':
        ensure(args)
    elif args.command == 'check-cache':
        manifest = check_data(args.data, args.dataset)
        configuration = json.loads((Path(args.outputs)/'collection_configuration.json').read_text(encoding='utf-8'))
        if configuration.get('data_manifest', {}).get('partition_policy') != manifest['partition_policy']:
            raise ValueError('Cached predictions use a different partition policy')
        data_io.validate_prepared_identity(configuration, manifest)
        if not (Path(args.outputs)/'streaming_parity.json').is_file():
            raise FileNotFoundError('Missing streaming_parity.json')
    else:
        from . import paper_runtime
        getattr(paper_runtime, args.command)(args)


if __name__ == '__main__':
    main()
