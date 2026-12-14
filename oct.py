"""CS4011 OCTMNIST experiment runner.

Trains ONE run on the training split and picks its checkpoint with the validation split.
The test split is never opened here; only evaluate.py opens it, after all runs exist.

Usage:
    python oct.py resnet18            # one run, settings from the RUNS table below
    python oct.py --help              # all options
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torchvision import models

ROOT = Path(__file__).resolve().parent
CLASSES = ('CNV', 'DME', 'Drusen', 'Normal')
SPLIT_SIZES = {'train': 97477, 'val': 10832, 'test': 1000}

# Official OCTMNIST files (MedMNIST, Zenodo record 10519652) and their published MD5 digests.
DATA = {28: ('octmnist.npz', 'c68d92d5b585d8d81f7112f81e2d0842'),
        64: ('octmnist_64.npz', 'e229e9440236b774d9f0dfef9d07bdaf')}

# Pretrained CNNs: torchvision architectures with ImageNet-1K weights.
FAMILIES = {
    'resnet18': (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    'mobilenet_v2': (models.mobilenet_v2, models.MobileNet_V2_Weights.IMAGENET1K_V2),
    'efficientnet_b0': (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
}
# CNNs trained from random initialization (they read the gray image as 1 channel).
SCRATCH = ('plain', 'plain_deep', 'residual')

# run name -> (model family, image size, class-weighted loss, training augmentation)
RUNS = {
    # 1) Main comparison: baseline CNN from scratch + three pretrained CNNs, all at 64 x 64.
    'baseline':        ('plain',           64, False, False),
    'resnet18':        ('resnet18',        64, False, False),
    'mobilenet_v2':    ('mobilenet_v2',    64, False, False),
    'efficientnet_b0': ('efficientnet_b0', 64, False, False),
    # 2) Do shortcuts help? The same 12-conv network without and with identity shortcuts.
    'plain_deep':      ('plain_deep',      64, False, False),
    'residual':        ('residual',        64, False, False),
    # 3) One change at a time on ResNet-18 (compare each with 'resnet18').
    'resnet_weight':   ('resnet18',        64, True,  False),   # class-weighted loss
    'resnet_augment':  ('resnet18',        64, False, True),    # training augmentation
    'resnet_28':       ('resnet18',        28, False, False),   # smaller input (28 x 28)
}
PRIMARY = ['baseline', 'resnet18', 'mobilenet_v2', 'efficientnet_b0']


# ----------------------------------------------------------------------------- models

class PlainCNN(nn.Module):
    """Baseline: four blocks of conv 3x3 -> BatchNorm -> ReLU -> max-pool
    with 16, 32, 64 and 96 channels, then average pooling to 2 x 2 and a 4-class linear layer."""

    def __init__(self):
        super().__init__()
        layers = []
        for c_in, c_out in [(1, 16), (16, 32), (32, 64), (64, 96)]:
            layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        self.net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(384, 4))

    def forward(self, x):
        return self.net(x)


class TwoConvBlock(nn.Module):
    """Two 3x3 convolutions that keep the number of channels.
    shortcut=True:  output = ReLU(x + F(x))  -> a ResNet basic block
    shortcut=False: output = ReLU(F(x))      -> the same layers without the shortcut"""

    def __init__(self, channels, shortcut):
        super().__init__()
        self.shortcut = shortcut
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.shortcut:
            out = out + x
        return F.relu(out)


class DeepCNN(nn.Module):
    """12 conv layers. Each of the four stages = one conv that changes the channel count,
    one TwoConvBlock, one max-pool. 'plain_deep' and 'residual' differ ONLY in the shortcut,
    so both have exactly the same layers and number of parameters."""

    def __init__(self, shortcut):
        super().__init__()
        layers = []
        for c_in, c_out in [(1, 16), (16, 32), (32, 64), (64, 96)]:
            layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                       nn.ReLU(inplace=True), TwoConvBlock(c_out, shortcut), nn.MaxPool2d(2)]
        self.net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(384, 4))

    def forward(self, x):
        return self.net(x)


def model_for(family, pretrained=False):
    """Build a model. Pretrained CNNs get their 1000-class ImageNet head replaced by a 4-class head."""
    if family == 'plain':
        return PlainCNN()
    if family == 'plain_deep':
        return DeepCNN(shortcut=False)
    if family == 'residual':
        return DeepCNN(shortcut=True)
    factory, weights = FAMILIES[family]
    net = factory(weights=weights if pretrained else None)
    if family == 'resnet18':
        net.fc = nn.Linear(net.fc.in_features, 4)
    else:
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, 4)
    return net


def trainable_parts(model, family, stage):
    """Which parts of a pretrained CNN learn in each transfer stage.
    frozen:   only the new classifier head
    finetune: the head + the last two stages of the backbone"""
    head = model.fc if family == 'resnet18' else model.classifier
    if stage == 'frozen':
        return [head]
    if family == 'resnet18':
        return [head, model.layer3, model.layer4]
    if family == 'mobilenet_v2':
        return [head, model.features[14:]]   # 160- and 320-channel stages + final 1x1 conv
    return [head, model.features[6:]]        # EfficientNet-B0: 192- and 320-channel stages + final 1x1 conv


def setup(model, family, stage):
    """Set requires_grad for this stage. Returns (parameters to optimize, parts in train mode)."""
    if family in SCRATCH:
        for p in model.parameters():
            p.requires_grad_(True)
        return list(model.parameters()), [model]
    for p in model.parameters():
        p.requires_grad_(False)
    parts = trainable_parts(model, family, stage)
    for part in parts:
        for p in part.parameters():
            p.requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad], parts


def train_mode(model, parts):
    """BatchNorm policy: frozen layers stay in eval mode, so their BatchNorm layers keep the
    ImageNet running statistics. Trainable parts are in train mode: dropout is active and the
    BatchNorm layers inside unfrozen stages update their statistics on OCT images."""
    model.eval()
    for part in parts:
        part.train()


# ----------------------------------------------------------------------------- data

def device_for(choice, threads):
    torch.set_num_threads(threads)
    if choice == 'auto':
        if torch.cuda.is_available():
            choice = 'cuda'
        elif torch.backends.mps.is_available():
            choice = 'mps'
        else:
            choice = 'cpu'
    if choice == 'cuda':
        torch.backends.cudnn.benchmark = True
    return torch.device(choice)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def data_file(size, data_dir):
    name, expected = DATA[size]
    p = Path(data_dir) / name
    if not p.is_file():
        raise FileNotFoundError(f'Missing {p}; run download_data.py')
    if md5(p) != expected:
        raise ValueError(f'Digest mismatch: {p}')
    return p


def read_data(size, data_dir, include_test=False):
    """Official splits as uint8 images (N, size, size) and int64 labels (N,)."""
    p = data_file(size, data_dir)
    splits = ('train', 'val', 'test') if include_test else ('train', 'val')
    with np.load(p, allow_pickle=False) as z:
        d = {s: (z[f'{s}_images'], z[f'{s}_labels'].astype(np.int64).ravel()) for s in splits}
    for s, (x, y) in d.items():
        assert x.shape == (len(y), size, size) and x.dtype == np.uint8, s
        assert set(y) == set(range(4)), s
        assert len(y) == SPLIT_SIZES[s], s
    return d


def indices(y, cap, seed):
    """All indices (cap <= 0), or a seeded class-stratified sample of `cap` indices."""
    if cap <= 0 or cap >= len(y):
        return np.arange(len(y))
    split = StratifiedShuffleSplit(n_splits=1, train_size=cap, random_state=seed)
    return np.sort(next(split.split(np.zeros(len(y)), y))[0])


def preprocess(x, family, stats, dev, aug=False):
    """uint8 images (N, H, W) -> float tensor for the model.
    Scratch CNNs:    1 channel, standardized with the training-set mean and std (stats).
    Pretrained CNNs: gray copied to 3 channels, ImageNet mean and std (what the weights expect).
    aug=True (training only): random horizontal flip and a small random brightness change."""
    x = x.to(dev, dtype=torch.float32).unsqueeze(1) / 255
    if aug:
        flip = torch.rand((len(x), 1, 1, 1), device=dev) < 0.5
        x = torch.where(flip, x.flip(-1), x)
        gain = 0.9 + 0.2 * torch.rand((len(x), 1, 1, 1), device=dev)
        x = (x * gain).clamp(0, 1)
    if family in SCRATCH:
        x = (x - stats[0]) / stats[1]
    else:
        x = x.expand(-1, 3, -1, -1)
        mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        x = (x - mean) / std
    return x.contiguous(memory_format=torch.channels_last)


def as_tensors(x, y):
    return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))


def batches(x, y, batch, order=None):
    for i in range(0, len(x), batch):
        ix = slice(i, i + batch) if order is None else order[i:i + batch]
        yield x[ix], y[ix]


# ----------------------------------------------------------------------------- metrics

def scores(y, p):
    """Accuracy, macro-F1, per-class precision/recall/F1 and the confusion matrix."""
    pr, re, f1, support = precision_recall_fscore_support(y, p, labels=range(4), zero_division=0)
    return {'accuracy': float(accuracy_score(y, p)), 'macro_f1': float(f1.mean()),
            'precision': pr.tolist(), 'recall': re.tolist(), 'f1': f1.tolist(), 'support': support.tolist(),
            'confusion': confusion_matrix(y, p, labels=range(4)).tolist()}


@torch.inference_mode()
def evaluate_one(model, x, y, family, stats, dev, batch):
    """Unweighted cross-entropy and scores on one split. Returns (metrics, logits)."""
    model.eval()
    outputs, loss = [], 0.0
    for xs, ys in batches(x, y, batch):
        out = model(preprocess(xs, family, stats, dev))
        loss += F.cross_entropy(out, ys.to(dev), reduction='sum').item()
        outputs.append(out.float().cpu())
    out = torch.cat(outputs)
    return {'loss': loss / len(y), **scores(y.numpy(), out.argmax(1).numpy())}, out


def save_ckpt(path, model, cfg, metrics, stage, epoch):
    tmp = path.with_suffix('.tmp')
    torch.save({'state': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                'config': cfg, 'validation': metrics, 'stage': stage, 'epoch': epoch}, tmp)
    tmp.replace(path)


def load_ckpt(path, dev):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    net = model_for(ckpt['config']['family']).to(dev, memory_format=torch.channels_last)
    net.load_state_dict(ckpt['state'])
    net.eval()
    return net, ckpt


# ----------------------------------------------------------------------------- training

def fit(run, args):
    out = Path(args.runs) / run
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'run.json').exists() and not args.overwrite:
        raise SystemExit(f'{out}/run.json already exists, use --overwrite or a different --runs directory')
    seed_all(args.seed)
    dev = device_for(args.device, args.threads)
    family, size, weighted, aug = RUNS[run]

    # 1) Data: training subset (all images by default) and the full validation split.
    data = read_data(size, args.data)
    xt, yt = data['train']
    xv, yv = data['val']
    it, iv = indices(yt, args.train_cap, args.seed), indices(yv, args.val_cap, args.seed)
    counts = np.bincount(yt[it], minlength=4)
    # Standardization statistics come from the training images only.
    if family in SCRATCH:
        sel = xt[it]
        stats = [float(sel.mean() / 255), float(max(sel.std() / 255, 1e-6))]
        del sel
    else:
        stats = [0.0, 1.0]   # unused: pretrained CNNs use ImageNet statistics
    x, y = as_tensors(xt[it], yt[it])
    vx, vy = as_tensors(xv[iv], yv[iv])
    del data, xt, yt, xv, yv
    np.savez_compressed(out / 'used_indices.npz', train=it, val=iv)

    # 2) Model, optional class weights and the training plan.
    pretrained = family not in SCRATCH
    model = model_for(family, pretrained=pretrained).to(dev, memory_format=torch.channels_last)
    class_weights = None
    if weighted:   # w(c) = N / (4 * n(c)): rare classes count more in the loss
        class_weights = torch.as_tensor(len(y) / (4 * counts), device=dev, dtype=torch.float32)
    if pretrained:
        plan = [('frozen', args.frozen_epochs, args.lr), ('finetune', args.fine_epochs, args.fine_lr)]
    else:
        plan = [('scratch', args.baseline_epochs, args.lr)]

    cfg = dict(run=run, family=family, size=size, weighted=weighted, augmentation=aug, stats=stats,
               seed=args.seed, train_count=len(y), val_count=len(vy), class_counts=counts.tolist(),
               batch=args.batch, optimizer='AdamW', weight_decay=args.weight_decay,
               criterion='CrossEntropyLoss', plan=plan,
               checkpoint_selection='highest validation macro-F1 over all epochs; first one kept when tied',
               batchnorm_policy=('frozen stage: all backbone BatchNorm layers in eval mode (ImageNet statistics); '
                                 'finetune stage: BatchNorm layers in the unfrozen stages update their statistics')
                                if pretrained else 'all layers trained',
               weight_source=str(FAMILIES[family][1].url) if pretrained else 'random initialization',
               pretraining_dataset='ImageNet-1K' if pretrained else None,
               framework=str(torch.__version__), device=str(dev),
               gpu=torch.cuda.get_device_name(0) if dev.type == 'cuda' else None,
               threads=args.threads, trainable={})
    if class_weights is not None:
        cfg['class_weights'] = class_weights.tolist()
    (out / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')

    # 3) Training. Every epoch is scored on validation; the best macro-F1 becomes best.pt.
    history, best_overall, frozen_best_state = [], -1.0, None
    start_run = time.monotonic()
    for stage, epochs, lr in plan:
        if stage == 'finetune':
            # Fine-tuning starts from the best frozen-stage epoch.
            model.load_state_dict(frozen_best_state)
        params, parts = setup(model, family, stage)
        cfg['trainable'][stage] = {'parameter_tensors': [n for n, p in model.named_parameters() if p.requires_grad],
                                   'parameter_count': sum(p.numel() for p in params)}
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=args.weight_decay)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        best_stage = -1.0
        for ep in range(1, epochs + 1):
            t0 = time.monotonic()
            train_mode(model, parts)
            total = 0.0
            order = torch.randperm(len(y))
            for xx, yy in batches(x, y, args.batch, order):
                yy = yy.to(dev)
                opt.zero_grad(set_to_none=True)
                loss = criterion(model(preprocess(xx, family, stats, dev, aug)), yy)
                loss.backward()
                opt.step()
                total += loss.item() * len(yy)
            met, _ = evaluate_one(model, vx, vy, family, stats, dev, args.batch)
            record = dict(stage=stage, epoch=ep, lr=lr, train_loss=total / len(y), val_loss=met['loss'],
                          val_f1=met['macro_f1'], val_accuracy=met['accuracy'],
                          seconds=round(time.monotonic() - t0, 3))
            history.append(record)
            (out / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
            print(f"{run} {stage} ep {ep}/{epochs}  train loss {record['train_loss']:.3f}  "
                  f"val loss {record['val_loss']:.3f}  val macro-F1 {record['val_f1']:.3f}  "
                  f"({record['seconds']:.0f}s)", flush=True)
            if met['macro_f1'] > best_stage:
                best_stage = met['macro_f1']
                if stage == 'frozen':
                    frozen_best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if met['macro_f1'] > best_overall:
                best_overall = met['macro_f1']
                save_ckpt(out / 'best.pt', model, cfg, met, stage, ep)
    cfg['training_minutes'] = round((time.monotonic() - start_run) / 60, 2)
    (out / 'run.json').write_text(json.dumps(cfg, indent=2) + '\n')
    print(f'{run}: best validation macro-F1 {best_overall:.4f}, {cfg["training_minutes"]} min', flush=True)


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run', choices=RUNS)
    p.add_argument('--data', type=Path, default=ROOT / 'data')
    p.add_argument('--runs', type=Path, default=ROOT / 'runs')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--train-cap', type=int, default=0, help='0 = the whole official training split')
    p.add_argument('--val-cap', type=int, default=0, help='0 = the whole official validation split')
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--baseline-epochs', type=int, default=15, help='epochs for CNNs trained from scratch')
    p.add_argument('--frozen-epochs', type=int, default=3, help='pretrained CNNs: head-only epochs')
    p.add_argument('--fine-epochs', type=int, default=12, help='pretrained CNNs: fine-tuning epochs')
    p.add_argument('--lr', type=float, default=1e-3, help='scratch training and frozen stage')
    p.add_argument('--fine-lr', type=float, default=1e-4, help='fine-tuning (10x smaller)')
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--overwrite', action='store_true')
    return p.parse_args()


if __name__ == '__main__':
    args = parse()
    fit(args.run, args)
