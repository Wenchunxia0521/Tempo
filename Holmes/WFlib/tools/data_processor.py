import torch
import numpy as np
from tqdm import tqdm
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

from .npz_dataset import NpzDataset

def length_align(X, seq_len):
    """
    Align the length of the sequences to the specified sequence length.
    
    Parameters:
    X (ndarray): Input sequences.
    seq_len (int): Desired sequence length.

    Returns:
    ndarray: Aligned sequences with the specified length.
    """
    if seq_len < X.shape[-1]:
        X = X[...,:seq_len]  # Truncate the sequence if seq_len is shorter than the sequence length
    if seq_len > X.shape[-1]:
        padding_num = seq_len - X.shape[-1]  # Calculate padding length
        pad_width = [(0, 0) for _ in range(len(X.shape) - 1)] + [(0, padding_num)]
        X = np.pad(X, pad_width=pad_width, mode="constant", constant_values=0)  # Pad the sequence with zeros
    return X

def load_data(data_path, feature_type, seq_len, num_tab=1):
    """
    Load and process data from a specified path.

    Parameters:
    data_path (str): Path to the data file.
    feature_type (str): Type of feature to extract.
    seq_len (int): Desired sequence length.

    Returns:
    tuple: Processed feature tensor and label tensor.
    """
    data = np.load(data_path)
    X = data["X"]
    y = data["y"]

    if feature_type == "DIR":
        X = np.sign(X)  # Directional feature
        X = length_align(X, seq_len)
        X = torch.tensor(X[:,np.newaxis], dtype=torch.float32)
    elif feature_type == "DT":
        X = length_align(X, seq_len)
        X = torch.tensor(X[:,np.newaxis], dtype=torch.float32)
    elif feature_type == "DT2":
        X_dir = np.sign(X)
        X_time = np.abs(X)
        X_time = np.diff(X_time)
        X_time[X_time < 0] = 0  # Ensure no negative values
        X_dir = length_align(X_dir, seq_len)[:, np.newaxis]
        X_time = length_align(X_time, seq_len)[:, np.newaxis]
        X = np.concatenate([X_dir, X_time], axis=1)
        X = torch.tensor(X, dtype=torch.float32)
    elif feature_type == "TAM":
        X = length_align(X, seq_len)
        X = torch.tensor(X[:,np.newaxis], dtype=torch.float32)
    elif feature_type in ["TAF", "MTAF"]:
        X = length_align(X, seq_len)
        X = torch.tensor(X, dtype=torch.float32)
    elif feature_type == "Origin":
        X = length_align(X, seq_len)
        return X, y
    else:
        raise ValueError(f"Feature type {feature_type} is not matched.")
    
    if num_tab == 1:
        y = torch.tensor(y, dtype=torch.int64)
    else:
        y = torch.tensor(y, dtype=torch.float32)

    return X, y

def load_iter(X, y, batch_size, is_train=True, num_workers=8, weight_sample=False):
    """
    Load data into an iterator for batch processing.

    Parameters:
    X (Tensor): Feature tensor.
    y (Tensor): Label tensor.
    batch_size (int): Number of samples per batch.
    is_train (bool): Whether the iterator is for training data.
    num_workers (int): Number of workers for data loading.
    weight_sample (bool): Whether to use weighted sampling.

    Returns:
    DataLoader: Data loader for batch processing.
    """
    if weight_sample:
        class_sample_count = np.unique(y.numpy(), return_counts=True)[1]
        weight = 1.0 / class_sample_count
        samples_weight = weight[y.numpy()]
        samples_weight = torch.from_numpy(samples_weight)
        sampler = torch.utils.data.sampler.WeightedRandomSampler(
            samples_weight, len(samples_weight)
        )
        dataset = torch.utils.data.TensorDataset(X, y)
        return torch.utils.data.DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers)
    dataset = torch.utils.data.TensorDataset(X, y)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=is_train, drop_last=is_train, num_workers=num_workers)


def load_file_iter(
    data_path,
    feature_type,
    seq_len,
    batch_size,
    is_train=True,
    num_workers=8,
    num_tabs=1,
    weight_sample=False,
):
    """Build a DataLoader whose feature samples remain file-backed."""
    dataset = NpzDataset(
        data_path,
        feature_type,
        seq_len,
        num_tabs=num_tabs,
    )
    if weight_sample:
        labels = dataset.labels
        if labels.ndim != 1:
            raise ValueError(
                "Weighted sampling requires one label per sample"
            )
        class_sample_count = np.unique(
            labels,
            return_counts=True,
        )[1]
        weight = 1.0 / class_sample_count
        samples_weight = torch.from_numpy(
            weight[labels.astype(np.intp, copy=False)]
        )
        sampler = torch.utils.data.sampler.WeightedRandomSampler(
            samples_weight,
            len(samples_weight),
        )
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
        )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        drop_last=is_train,
        num_workers=num_workers,
    )

def extract_temporal_feature(X, feat_length=1000):
    abs_X = np.absolute(X)
    new_X = []

    for idx in tqdm(range(X.shape[0])):
        temporal_array = np.zeros((2,feat_length))
        loading_time =  abs_X[idx].max()
        if loading_time == 0:
            new_X.append(temporal_array)
            continue
        interval = 1.0 * loading_time / feat_length

        for packet in X[idx]:
            if packet == 0:
                break
            elif packet > 0:
                order = int(packet / interval)
                if order >= feat_length:
                    order = feat_length - 1
                temporal_array[0][order] += 1
            else:
                order = int(-packet / interval)
                if order >= feat_length:
                    order = feat_length - 1
                temporal_array[1][order] += 1
        new_X.append(temporal_array)
    new_X = np.array(new_X)
    return new_X

def fast_count_burst(arr):
    diff = np.diff(arr)
    change_indices = np.nonzero(diff)[0]
    segment_starts = np.insert(change_indices + 1, 0, 0)
    segment_ends = np.append(change_indices, len(arr) - 1)
    segment_lengths = segment_ends - segment_starts + 1
    segment_signs = np.sign(arr[segment_starts])
    adjusted_lengths = segment_lengths * segment_signs

    return adjusted_lengths

def agg_interval(packets):
    features = []
    features.append([np.sum(packets>0), np.sum(packets<0)])

    dirs = np.sign(packets)
    assert not np.any(dirs == 0), "Array contains zero!"
    bursts = fast_count_burst(dirs)
    features.append([np.sum(bursts>0), np.sum(bursts<0)])

    pos_bursts = bursts[bursts>0]
    neg_bursts = np.abs(bursts[bursts<0])
    vals = []
    if len(pos_bursts) == 0:
        vals.append(0)
    else:
        vals.append(np.mean(pos_bursts))
    if len(neg_bursts) == 0:
        vals.append(0)
    else:
        vals.append(np.mean(neg_bursts))
    features.append(vals)

    return np.array(features, dtype=np.float32)

def agg_interval2(packets):
    features = []
    features.append(np.sum(packets>0))
    features.append(np.sum(packets<0))

    pos_packets = packets[packets>0]
    neg_packets = np.abs(packets[packets<0])
    features.append(np.sum(np.diff(pos_packets)))
    features.append(np.sum(np.diff(neg_packets)))

    dirs = np.sign(packets)
    assert not np.any(dirs == 0), "Array contains zero!"
    bursts = fast_count_burst(dirs)
    features.append(np.sum(bursts>0))
    features.append(np.sum(bursts<0))

    pos_bursts = bursts[bursts>0]
    neg_bursts = np.abs(bursts[bursts<0])
    if len(pos_bursts) == 0:
        features.append(0)
    else:
        features.append(np.mean(pos_bursts))
    if len(neg_bursts) == 0:
        features.append(0)
    else:
        features.append(np.mean(neg_bursts))

    return np.array(features, dtype=np.float32)

def process_MTAF(index, sequence, interval, max_len):
    packets = np.trim_zeros(sequence, "fb")
    abs_packets = np.abs(packets)
    TAF = np.zeros((8, max_len))
    if abs_packets.shape[0] == 0:
        return index, TAF

    st_time = abs_packets[0]
    st_pos = 0

    for interval_idx in range(max_len):
        ed_time = (interval_idx + 1) * interval
        if interval_idx == max_len - 1:
            ed_pos = abs_packets.shape[0]
        else:
            ed_pos = np.searchsorted(abs_packets, st_time + ed_time)

        assert ed_pos >= st_pos, f"{index}: st:{st_pos} -> ed:{ed_pos}"
        if st_pos < ed_pos:
            cur_packets = packets[st_pos:ed_pos]
            TAF[..., interval_idx] = agg_interval2(cur_packets)
        st_pos = ed_pos
    
    return index, TAF


def _extract_parallel(
    sequences,
    processor,
    feature_shape,
    dtype,
    num_workers,
    processor_args=(),
    row_transform=None,
    output_path=None,
):
    if num_workers <= 0:
        raise ValueError("num_workers must be positive")

    num_sequences = sequences.shape[0]
    output_shape = (num_sequences, *feature_shape)
    if output_path is None:
        output = np.zeros(output_shape, dtype=dtype)
    else:
        output = np.lib.format.open_memmap(
            output_path,
            mode="w+",
            dtype=dtype,
            shape=output_shape,
        )

    if num_sequences == 0:
        if isinstance(output, np.memmap):
            output.flush()
        return output

    worker_count = min(num_workers, num_sequences)

    def submit(executor, index):
        row = sequences[index]
        if row_transform is not None:
            row = row_transform(row)
        return executor.submit(
            processor,
            index,
            row,
            *processor_args,
        )

    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        next_index = 0
        pending = set()
        max_pending = min(num_sequences, worker_count * 2)
        while next_index < max_pending:
            pending.add(submit(executor, next_index))
            next_index += 1

        with tqdm(total=num_sequences) as pbar:
            while pending:
                completed, pending = wait(
                    pending,
                    return_when=FIRST_COMPLETED,
                )
                try:
                    for future in completed:
                        index, result = future.result()
                        output[index] = result
                        pbar.update(1)

                        if next_index < num_sequences:
                            pending.add(submit(executor, next_index))
                            next_index += 1
                except BaseException:
                    for future in pending:
                        future.cancel()
                    raise

    if isinstance(output, np.memmap):
        output.flush()
    return output


def extract_MTAF(sequences, num_workers=30):
    """
    Extract the TAF from sequences.

    Parameters:
    sequences (ndarray): Input sequences.

    Returns:
    ndarray: Extracted TAF.
    """
    interval = 20
    max_len = 8000
    return _extract_parallel(
        sequences,
        process_MTAF,
        (8, max_len),
        np.float64,
        num_workers,
        processor_args=(interval, max_len),
        row_transform=lambda row: (
            row.astype(np.float32, copy=True) * np.float32(1000)
        ),
    )

def process_TAF(index, sequence, interval, max_len):
    packets = np.trim_zeros(sequence, "fb").astype(np.float32, copy=True)
    packets *= np.float32(1000)
    abs_packets = np.abs(packets)
    TAF = np.zeros((3, 2, max_len), dtype=np.float32)
    if abs_packets.shape[0] == 0:
        return index, TAF

    st_time = abs_packets[0]
    st_pos = 0

    for interval_idx in range(max_len):
        ed_time = (interval_idx + 1) * interval
        if interval_idx == max_len - 1:
            ed_pos = abs_packets.shape[0]
        else:
            ed_pos = np.searchsorted(abs_packets, st_time + ed_time)

        assert ed_pos >= st_pos, f"{index}: st:{st_pos} -> ed:{ed_pos}"
        if st_pos < ed_pos:
            cur_packets = packets[st_pos:ed_pos]
            TAF[:, :, interval_idx] = agg_interval(cur_packets)
        st_pos = ed_pos
    
    return index, TAF

def extract_TAF(sequences, num_workers=4, output_path=None):
    """
    Extract the TAF from sequences.

    Parameters:
    sequences (ndarray): Input sequences.

    Returns:
    ndarray: Extracted TAF.
    """
    interval = 40
    max_len = 2000
    return _extract_parallel(
        sequences,
        process_TAF,
        (3, 2, max_len),
        np.float32,
        num_workers,
        processor_args=(interval, max_len),
        output_path=output_path,
    )

def process_TAM(index, sequence, maximum_load_time, max_matrix_len):
    feature = np.zeros((2, max_matrix_len))  # Initialize feature matrix

    for pack in sequence:
        if pack == 0:
            break  # End of sequence
        elif pack > 0:
            if pack >= maximum_load_time:
                feature[0, -1] += 1  # Assign to the last bin if it exceeds maximum load time
            else:
                idx = int(pack * (max_matrix_len - 1) / maximum_load_time)
                feature[0, idx] += 1
        else:
            pack = np.abs(pack)
            if pack >= maximum_load_time:
                feature[1, -1] += 1  # Assign to the last bin if it exceeds maximum load time
            else:
                idx = int(pack * (max_matrix_len - 1) / maximum_load_time)
                feature[1, idx] += 1
    return index, feature

def extract_TAM(sequences, num_workers=30):
    """
    Extract the Traffic Analysis Matrix (TAM) from sequences.

    Parameters:
    sequences (ndarray): Input sequences.

    Returns:
    ndarray: Extracted TAM features.
    """
    maximum_load_time = 80  # Maximum load time for packets
    max_matrix_len = 1800  # Maximum length of the matrix
    return _extract_parallel(
        sequences,
        process_TAM,
        (2, max_matrix_len),
        np.float64,
        num_workers,
        processor_args=(maximum_load_time, max_matrix_len),
    )
