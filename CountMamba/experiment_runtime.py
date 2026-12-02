"""Complete CountMamba training and incremental output collection for AutoDL."""
from dataclasses import asdict
import json
import importlib.metadata
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .experiment import write_json
from .experiment_core import WTCMConfig, validate_pairs, count_matrix, iter_observations, FlowOutput
from .CountMamba.model_CountMamba import CountMambaModel as TrainingModel
from .EarlyStage.model_CountMamba import CountMambaModel as StreamingModel
from .CountMamba.util import adjust_learning_rate


def require_cuda(device):
    device = torch.device(device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('Formal CountMamba requires the full Linux/CUDA Mamba environment; no CPU substitute is used.')
    if device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    torch.cuda.set_device(device)
    return device


class PreparedDataset(Dataset):
    def __init__(self, folder, split, config):
        self.folder = Path(folder)
        self.config = config
        self.manifest = json.loads((self.folder/'data_manifest.json').read_text(encoding='utf-8'))
        with np.load(self.folder/'splits.npz', allow_pickle=False) as splits:
            self.indices = np.asarray(splits[split+'_idx'], dtype=np.int64)
        self.X = np.load(self.folder/'X.npy', mmap_mode='r', allow_pickle=False)
        self.y = np.load(self.folder/'y.npy', mmap_mode='r', allow_pickle=False)

    def __len__(self):
        return len(self.indices)

    def pairs(self, sample_id):
        row = self.X[sample_id, :self.manifest['packet_limit']]
        return validate_pairs(row)

    def __getitem__(self, index):
        sample_id = int(self.indices[index])
        values, last = count_matrix(self.pairs(sample_id), self.config)
        if self.config.log_transform:
            values = np.log1p(values)
        return values[None].astype(np.float32), last, int(self.y[sample_id])


def build_training(configuration, device):
    wtcm = WTCMConfig(**configuration['wtcm'])
    return TrainingModel(num_classes=configuration['num_classes'], drop_path_rate=0.2,
                         embed_dim=configuration['embed_dim'], depth=configuration['depth'],
                         patch_size=wtcm.channels, max_matrix_len=wtcm.max_matrix_len,
                         early_stage=True, num_tabs=1, fine_predict=False).to(device)


def build_streaming(configuration, state_dict, device):
    wtcm = WTCMConfig(**configuration['wtcm'])
    model = StreamingModel(num_classes=configuration['num_classes'], drop_path_rate=0.2,
                           embed_dim=configuration['embed_dim'], depth=configuration['depth'],
                           num_patches=wtcm.max_matrix_len//6, patch_size=wtcm.channels).to(device)
    model.load_state_dict(state_dict, strict=True)
    return model.eval()


def run_stream(model, pairs, configuration, device):
    wtcm = WTCMConfig(**configuration['wtcm'])
    cache = SimpleNamespace(key_value_memory_dict={})
    committed_history = torch.zeros((1, 1, configuration['embed_dim']), device=device)
    outputs = []
    for frame in iter_observations(pairs, wtcm):
        values = np.log1p(frame.features) if wtcm.log_transform else frame.features
        tensor = torch.from_numpy(values.astype(np.float32))[None, None].to(device)
        logits, next_history = model.forward_step(tensor, cache, committed_history, frame.position, update=frame.commit)
        if frame.commit:
            committed_history = next_history
        # Empty groups still update model state, but are not packet-based
        # identification opportunities before the first observed packet.
        if frame.packets:
            score, prediction = torch.softmax(logits.flatten(), dim=-1).max(dim=-1)
            outputs.append((int(prediction), float(score), frame.packets, frame.terminal, logits.detach().flatten()))
    return outputs


@torch.no_grad()
def train(args):
    device = require_cuda(args.device)
    if args.epochs < 1 or args.batch_size < 1 or args.num_aug < 1:
        raise ValueError('epochs, batch size and augmentation count must be positive')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    data_manifest = json.loads((Path(args.data)/'data_manifest.json').read_text(encoding='utf-8'))
    wtcm = WTCMConfig()
    if args.num_aug > wtcm.max_matrix_len//6:
        raise ValueError('num_aug exceeds the number of model positions')
    configuration = {'wtcm': asdict(wtcm), 'num_classes': data_manifest['num_classes'],
                     'embed_dim': args.embed_dim, 'depth': args.depth, 'num_aug': args.num_aug,
                     'epochs': args.epochs, 'batch_size': args.batch_size, 'seed': args.seed,
                     'lr': 2e-3, 'min_lr': 1e-6, 'warmup_epochs': 0, 'weight_decay': 0.01,
                     'packet_limit': data_manifest['packet_limit'], 'training_split': 'train',
                     'selection_split': 'model_val', 'input_layout': data_manifest['source_layout'],
                     'cell_bytes': data_manifest['cell_bytes'], 'data': str(Path(args.data).resolve())}
    configuration['scenario'] = data_manifest.get('scenario', 'closed-world')
    configuration['data_manifest'] = data_manifest
    write_json(output/'configuration.json', configuration)
    packages = {}
    for name in ('numpy', 'timm', 'einops', 'mamba-ssm', 'causal-conv1d', 'scikit-learn', 'tqdm'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    write_json(output/'environment.json', {'python': sys.version, 'torch': torch.__version__, 'cuda': torch.version.cuda,
                                          'gpu': torch.cuda.get_device_name(device), 'packages': packages})
    train_data, val_data = (PreparedDataset(args.data, name, wtcm) for name in ('train', 'model_val'))
    loaders = [DataLoader(data, batch_size=args.batch_size, shuffle=(i==0), num_workers=args.workers,
                          pin_memory=True, drop_last=(i==0)) for i, data in enumerate((train_data, val_data))]
    if not len(loaders[0]):
        raise ValueError('batch size leaves zero full training batches')
    model = build_training(configuration, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=configuration['lr'], weight_decay=configuration['weight_decay'])
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    schedule = SimpleNamespace(**configuration)
    best_f1 = -1.0
    with (output/'training.csv').open('x', encoding='utf-8') as log:
        log.write('epoch,train_loss,model_val_accuracy,model_val_macro_f1\n')
        for epoch in range(args.epochs):
            model.train()
            total_loss, samples = 0.0, 0
            for step, (values, indices, labels) in enumerate(tqdm(loaders[0], desc=f'CountMamba train {epoch+1}/{args.epochs}')):
                adjust_learning_rate(optimizer, epoch+step/len(loaders[0]), schedule)
                values, indices, labels = values.to(device), indices.to(device), labels.to(device).long()
                optimizer.zero_grad(set_to_none=True)
                logits = model(values, indices)
                n, length, classes = logits.shape
                choices = torch.rand(n, length, device=device).argsort(dim=1)[:, :args.num_aug]
                selected = torch.gather(logits, 1, choices[..., None].expand(-1, -1, classes))
                targets = labels[:, None].expand(-1, args.num_aug)
                loss = criterion(selected.reshape(-1, classes), targets.reshape(-1))
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach())*n
                samples += n
            model.eval()
            matrix = np.zeros((configuration['num_classes'], configuration['num_classes']), dtype=np.int64)
            with torch.no_grad():
                for values, indices, labels in tqdm(loaders[1], desc='model_val only'):
                    predictions = model(values.to(device), indices.to(device)).argmax(-1).cpu().numpy()
                    np.add.at(matrix, (labels.numpy(), predictions), 1)
            denominator = matrix.sum(0)+matrix.sum(1)
            f1 = np.divide(2*np.diag(matrix), denominator, out=np.zeros(len(matrix)), where=denominator>0).mean()
            accuracy = np.trace(matrix)/matrix.sum()
            log.write(f'{epoch+1},{total_loss/samples},{accuracy},{f1}\n')
            log.flush()
            state = {'model': model.state_dict(), 'configuration': configuration, 'epoch': epoch+1,
                     'model_val_accuracy': float(accuracy), 'model_val_macro_f1': float(f1)}
            torch.save(state, output/'last_model.pt')
            if f1 > best_f1:
                best_f1 = float(f1)
                torch.save(state, output/'best_model.pt')
            print(f'epoch={epoch+1} model_val_accuracy={accuracy:.6f} macro_f1={f1:.6f}', flush=True)
