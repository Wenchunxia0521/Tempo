"""Small shared contract for raw-input computation timing (no Torch import)."""
import platform
import numpy as np


def amp_enabled(precision, device_type):
    if precision not in ('fp32', 'amp'):
        raise ValueError('precision must be fp32 or amp')
    if precision == 'amp' and device_type != 'cuda':
        raise ValueError('AMP timing requires CUDA')
    return precision == 'amp'


def configure_compute(torch):
    """Do not silently use TF32 in an explicitly FP32 comparison."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def runtime_environment(torch, device):
    return dict(gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                cpu=platform.processor(), platform=platform.platform(),
                python=platform.python_version(), torch=torch.__version__,
                cuda=torch.version.cuda, numpy=np.__version__,
                cudnn=torch.backends.cudnn.version(),
                torch_threads=torch.get_num_threads(),
                torch_interop_threads=torch.get_num_interop_threads(),
                matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_tf32=torch.backends.cudnn.allow_tf32)


def decision_summary(labels, predictions, packets):
    y, p, n = (np.asarray(values) for values in (labels, predictions, packets))
    if y.ndim != 1 or not len(y) or p.shape != y.shape or n.shape != y.shape:
        raise ValueError('timed labels, predictions and packet counts must align')
    if np.any(n <= 0) or not np.all(np.isfinite(n)):
        raise ValueError('actual observed packet counts must be positive and finite')
    classes = np.union1d(y, p)
    f1 = []
    for label in classes:
        tp = np.sum((y == label) & (p == label))
        f1.append(2 * tp / (np.sum(y == label) + np.sum(p == label)))
    return dict(accuracy=float(np.mean(y == p)), macro_f1=float(np.mean(f1)),
                mean_packets=float(np.mean(n)))


def fixed_prefix_costs(rows, packet_budget):
    """Untimed accounting metadata; does not decode or build model features."""
    if packet_budget < 1:
        raise ValueError('packet_budget must be positive')
    costs = []
    for row in rows:
        values = row[:, 1] if row.ndim == 2 else row
        padding = np.flatnonzero(values == 0)
        available = int(padding[0]) if len(padding) else len(row)
        costs.append(min(available, packet_budget))
    return np.asarray(costs, dtype=np.int64)
