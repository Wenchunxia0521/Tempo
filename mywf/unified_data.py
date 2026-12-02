"""Unified author-source datasets and frozen flow partitions (NumPy only).

python -m mywf.unified_data build
python -m mywf.unified_data audit
"""
import argparse
import csv
import json
from pathlib import Path
import struct
import tempfile
import zipfile

import numpy as np
from numpy.lib import format as npformat

PROTOCOL = 'countmamba_author_shared_v1'
POLICY = 'author train/test unchanged; stratified half-valid model_val/calibration'
ZERO_TIME_MARKER = float(np.nextafter(np.float32(0), np.float32(1)))
DOMAINS = {'CW':'CW', 'OW':'OW', 'FRONT':'Front', 'WTF-PAD':'WTF-PAD'}
TEMPO_PAIR_ROOT = 'runs/tempo_pairs'
ROLES = ('train','model_val','calibration','test')


def dataset_source(dataset, root='datasets'):
    """Locate the processed archive inside its published dataset directory."""
    domain = str(dataset).upper()
    if domain not in DOMAINS:
        raise ValueError('Dataset must be CW, OW, FRONT or WTF-PAD')
    return (Path(root) / domain / (DOMAINS[domain] + '.npz')).as_posix()


def source_partition_dir(dataset, root='datasets'):
    """The original train/valid/test archives sit beside the processed archive."""
    return Path(dataset_source(dataset, root)).parent


def tempo_pair_source(dataset, root=TEMPO_PAIR_ROOT):
    """Locate the derived timestamp and signed-length archive used by Tempo."""
    return dataset_source(dataset, root)


def npy_header(stream):
    version = npformat.read_magic(stream)
    reader = npformat.read_array_header_1_0 if version == (1,0) else npformat.read_array_header_2_0
    return reader(stream)


def memmap_member(path, name):
    """Map a stored NPZ member, including ZIP64 local headers."""
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(name+'.npy')
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError('Memory mapped dataset must use uncompressed ZIP members')
    with path.open('rb') as source:
        source.seek(info.header_offset)
        header = struct.unpack('<4s5H3I2H', source.read(30))
        if header[0] != b'PK\x03\x04':
            raise ValueError('Invalid ZIP local header')
        source.seek(header[-2]+header[-1], 1)
        shape, fortran, dtype = npy_header(source)
        offset = source.tell()
    if dtype.hasobject:
        raise ValueError('Object arrays are not permitted')
    return np.memmap(path, mode='r', dtype=dtype, offset=offset, shape=shape,
                     order='F' if fortran else 'C')


def encode_pairs(block):
    data = np.asarray(block)
    if data.ndim != 3 or data.shape[-1] != 2 or data.dtype.kind != 'f' or not np.isfinite(data).all():
        raise ValueError('Expected finite floating point timestamp/signed-length pairs')
    times, sizes = data[:,:,0], data[:,:,1]
    valid = sizes != 0
    lengths = valid.sum(axis=1).astype(np.int32)
    if np.any(lengths == 0) or not np.array_equal(valid, np.arange(data.shape[1])[None,:] < lengths[:,None]):
        raise ValueError('Only trailing padding is permitted, and each flow must be nonempty')
    if np.any(times[~valid] != 0) or np.any(times[valid] < 0):
        raise ValueError('Invalid padding or negative packet time')
    if np.any((np.diff(times,axis=1) < -1e-4) & valid[:,1:]):
        raise ValueError('Timestamp regression exceeds capture-jitter tolerance')
    if np.any(times[valid] == ZERO_TIME_MARKER):
        raise ValueError('Source packet time collides with reserved zero-time encoding')
    encoded = np.where(times == 0, ZERO_TIME_MARKER, times) * np.sign(sizes)
    return encoded, lengths, int(np.sum(valid & (times == 0)))


def decode_trace(row):
    values = np.asarray(row)
    if values.ndim != 1:
        raise ValueError('Expected one-dimensional signed trace')
    nonzero = np.flatnonzero(values != 0)
    if not len(nonzero):
        raise ValueError('Trace must contain at least one packet')
    valid = values[:nonzero[-1]+1]
    if np.any(valid == 0):
        raise ValueError('Padding zeros must be trailing')
    timestamps = np.abs(valid).astype(np.float64)
    timestamps[timestamps == ZERO_TIME_MARKER] = 0
    if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) < -1e-4):
        raise ValueError('Invalid timestamps or regression exceeds 0.1ms tolerance')
    np.maximum.accumulate(timestamps, out=timestamps)
    return timestamps, np.where(valid > 0,1,-1).astype(np.int8)


def author_splits(partition_labels, *, seed=2026):
    train, valid, test = (np.asarray(partition_labels[name]) for name in ('train','valid','test'))
    joined = np.concatenate((train,valid,test))
    classes = np.unique(joined)
    if not np.array_equal(classes,np.arange(len(classes))):
        raise ValueError('Source labels must be consecutive from zero')
    if not all(np.array_equal(np.unique(x),classes) for x in (train,valid,test)):
        raise ValueError('Every author partition must contain every class')
    rng = np.random.default_rng(seed)
    model_val, calibration = [], []
    for label in classes:
        ids = np.flatnonzero(valid == label)
        if len(ids) < 2:
            raise ValueError('Each validation class needs at least two flows')
        ids = rng.permutation(ids)+len(train)
        middle = (len(ids)+1)//2
        model_val.extend(ids[:middle]); calibration.extend(ids[middle:])
    return dict(train_idx=np.arange(len(train),dtype=np.int64),
                model_val_idx=np.sort(np.array(model_val,dtype=np.int64)),
                calibration_idx=np.sort(np.array(calibration,dtype=np.int64)),
                test_idx=np.arange(len(train)+len(valid),len(joined),dtype=np.int64),
                seed=np.asarray(seed,dtype=np.int64))


def fixed_split_arrays(source, labels):
    source = Path(source)
    manifest, sidecar = source.with_suffix('.manifest.json'), source.with_suffix('.splits.npz')
    if not manifest.is_file() and not sidecar.is_file():
        return None
    if not manifest.is_file() or not sidecar.is_file():
        raise FileNotFoundError(f'Unified data requires both {manifest} and {sidecar}')
    description = json.loads(manifest.read_text(encoding='utf-8'))
    if description.get('protocol') != PROTOCOL:
        raise ValueError('Unrecognized unified dataset protocol')
    with np.load(sidecar,allow_pickle=False) as data:
        result = {name:data[name] for name in data.files}
    if not np.array_equal(result.pop('source_labels'),labels):
        raise ValueError('Fixed split source labels do not match dataset row order')
    from mywf.native_protocol import canonical_splits
    scenario = 'open-world' if description['dataset'] == 'OW' else 'closed-world'
    canonical = canonical_splits(result,np.asarray(labels),scenario=scenario)
    # OW stores both representations; verify their unions are genuinely identical.
    for role in ROLES:
        if not np.array_equal(result[role+'_idx'],canonical[role]):
            raise ValueError('Flat and grouped fixed split indices disagree')
    return result


def inspect_source(folder):
    result = {}
    for role in ('train','valid','test'):
        path = Path(folder)/(role+'.npz')
        with zipfile.ZipFile(path) as archive:
            labels = np.load(archive.open('y.npy'),allow_pickle=False)
            with archive.open('X.npy') as stream:
                shape,fortran,dtype = npy_header(stream)
        if (len(shape)!=3 or shape[2]!=2 or not shape[0] or not shape[1] or fortran
                or dtype.kind!='f' or labels.shape!=(shape[0],) or labels.dtype.kind not in 'iu'):
            raise ValueError(f'Invalid author partition: {path}')
        result[role] = dict(shape=shape,dtype=dtype,labels=labels,path=path)
    return result


def iter_source_blocks(info, chunk_size):
    with zipfile.ZipFile(info['path']) as archive:
        with archive.open('X.npy') as stream:
            npy_header(stream)
            for start in range(0, info['shape'][0], chunk_size):
                count = min(chunk_size,info['shape'][0]-start)
                size = count*info['shape'][1]*2*info['dtype'].itemsize
                raw = stream.read(size)
                if len(raw)!=size:
                    raise ValueError(f'Truncated source: {info["path"]}')
                yield start,np.frombuffer(raw,dtype=info['dtype']).reshape(count,info['shape'][1],2)


def build_dataset(raw_folder, output, *, dataset, seed=2026, chunk_size=256,
                  representation='signed-time'):
    if representation not in ('signed-time', 'pairs'):
        raise ValueError('representation must be signed-time or pairs')
    output = Path(output)
    targets = [output,*(output.with_suffix(s) for s in ('.splits.npz','.manifest.json','.rows.csv'))]
    if any(path.exists() for path in targets):
        raise FileExistsError(f'Will not overwrite dataset or sidecars: {output}')
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive')
    infos = inspect_source(raw_folder)
    labels = np.concatenate([x['labels'] for x in infos.values()]).astype(np.int64)
    parts = author_splits({role:x['labels'] for role,x in infos.items()},seed=seed)
    if dataset=='OW':
        if len(np.unique(labels))!=96:
            raise ValueError('OW requires monitored labels 0..94 and unmonitored label95')
        for role in ROLES:
            ids = parts[role+'_idx']
            parts['known_'+role+'_idx'] = ids[labels[ids]<95]
            parts['unknown_'+role+'_idx'] = ids[labels[ids]==95]
    width = max(x['shape'][1] for x in infos.values())
    output_shape = (len(labels), width, 2) if representation == 'pairs' else (len(labels), width)
    dtype = np.result_type(*[x['dtype'] for x in infos.values()])
    lengths = np.zeros(len(labels),dtype=np.int32)
    zero_count = 0
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.convert-',dir=output.parent) as temporary:
        stage = Path(temporary)/output.name
        mapping_path = stage.with_suffix('.rows.csv')
        with zipfile.ZipFile(stage,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as archive:
            with archive.open('X.npy','w',force_zip64=True) as writer, mapping_path.open('x',newline='',encoding='utf-8') as mapping:
                npformat.write_array_header_2_0(writer,dict(shape=output_shape,fortran_order=False,
                                                           descr=npformat.dtype_to_descr(dtype)))
                rows = csv.writer(mapping)
                rows.writerow(['sample_id','original_partition','original_row'])
                offset = 0
                for role,info in infos.items():
                    for start,block in iter_source_blocks(info,chunk_size):
                        signed,counts,zeros = encode_pairs(block)
                        shape = (len(block), width, 2) if representation == 'pairs' else (len(block), width)
                        canonical = np.zeros(shape,dtype=dtype)
                        canonical[:,:signed.shape[1]] = block if representation == 'pairs' else signed
                        writer.write(canonical.tobytes(order='C'))
                        lengths[offset+start:offset+start+len(block)] = counts
                        zero_count += zeros
                        rows.writerows((offset+i,role,i) for i in range(start,start+len(block)))
                    offset += info['shape'][0]
                    print(f'{dataset}: converted {role}, {offset}/{len(labels)} flows',flush=True)
            for name,value in [('y',labels),('lengths',lengths)]:
                with archive.open(name+'.npy','w',force_zip64=True) as writer:
                    npformat.write_array(writer,value,allow_pickle=False)
        with stage.with_suffix('.splits.npz').open('xb') as stream:
            np.savez(stream,**parts,source_labels=labels)
        manifest = dict(protocol=PROTOCOL,dataset=dataset,source=str(Path(raw_folder).resolve()),
                        shape=list(output_shape),dtype=str(dtype),num_classes=len(np.unique(labels)),
                        original_partition_counts={r:info['shape'][0] for r,info in infos.items()},
                        split_counts={r:len(parts[r+'_idx']) for r in ROLES},split_seed=seed,
                        partition_policy=POLICY,zero_time_marker=ZERO_TIME_MARKER,zero_time_packets=zero_count,
                        mean_available_packets=float(lengths.mean()),minimum_packets=int(lengths.min()),
                        maximum_packets=int(lengths.max()),sample_id_order='author train -> valid -> test; original row order',
                        input_note='X magnitude encodes timestamps, sign encodes direction; real zero times use reversible marker. Original signed sizes remain in source pairs.')
        manifest['representation'] = representation
        if representation == 'pairs':
            manifest['input_note'] = 'X stores original timestamp and signed packet length pairs, including real zero-time packets.'
        stage.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
        for target in targets:
            if target.exists():
                raise FileExistsError(target)
        for target in targets:
            (Path(temporary)/target.name).rename(target)
    return manifest


def audit_dataset(source, raw_folder, *, chunk_size=256):
    source = Path(source)
    x,y,lengths = (memmap_member(source,name) for name in ('X','y','lengths'))
    parts = fixed_split_arrays(source,y)
    infos = inspect_source(raw_folder)
    offset = 0
    for role,info in infos.items():
        if not np.array_equal(y[offset:offset+info['shape'][0]],info['labels']):
            raise ValueError('Converted labels differ from raw author labels')
        for start,block in iter_source_blocks(info,chunk_size):
            actual = np.asarray(x[offset+start:offset+start+len(block)])
            expected_valid = block[:,:,1]!=0
            counts = expected_valid.sum(1)
            if not np.array_equal(lengths[offset+start:offset+start+len(block)],counts):
                raise ValueError('Packet counts differ from source')
            if x.ndim == 3:
                if not np.array_equal(actual[:, :block.shape[1]], block) or np.any(actual[:, block.shape[1]:] != 0):
                    raise ValueError('Packet timestamp/length pairs differ from source')
                continue
            if not np.array_equal(np.sign(actual[:,:block.shape[1]]),np.sign(block[:,:,1])):
                raise ValueError('Packet directions differ from source')
            times = np.abs(actual[:,:block.shape[1]]).copy()
            times[times==ZERO_TIME_MARKER]=0
            if not np.array_equal(times,block[:,:,0]) or np.any(actual[:,block.shape[1]:]!=0):
                raise ValueError('Packet timestamps or padding differ from source')
        offset += info['shape'][0]
    if offset!=len(y):
        raise ValueError('Author source row count differs from dataset')
    return dict(dataset=source.stem,rows_verified=offset,split_counts={r:len(parts[r+'_idx']) for r in ROLES},
                all_packet_times_and_directions_exact=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['build','audit'])
    parser.add_argument('--datasets',nargs='+',choices=list(DOMAINS),default=list(DOMAINS))
    parser.add_argument('--source-root', default='datasets')
    parser.add_argument('--output-root', default=TEMPO_PAIR_ROOT)
    parser.add_argument('--seed',type=int,default=2026)
    parser.add_argument('--chunk-size',type=int,default=256)
    parser.add_argument('--representation', choices=['signed-time', 'pairs'], default='pairs',
                        help='pairs retains the original signed packet lengths required by Tempo')
    args = parser.parse_args(argv)
    reports = []
    for dataset in args.datasets:
        raw = source_partition_dir(dataset, args.source_root)
        output = Path(dataset_source(dataset,args.output_root))
        if args.command=='build':
            result = build_dataset(raw,output,dataset=dataset,seed=args.seed,chunk_size=args.chunk_size,
                                   representation=args.representation)
        else:
            result = audit_dataset(output,raw,chunk_size=args.chunk_size)
        reports.append(result)
        print(json.dumps(result,ensure_ascii=False),flush=True)
    return reports


if __name__=='__main__':
    main()
