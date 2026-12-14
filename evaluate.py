"""Final evaluation of the saved checkpoints. This is the ONLY script that opens the test split,
and it refuses to run until every planned run has finished.

Usage:  python evaluate.py [--device cpu] [--threads 4]
Writes results/: metrics.csv, summary.json, dataset_audit.json, confusion and learning-curve
figures per run, per-image test predictions, predictions.png and the demo image oct_test_0000.png.
"""
import argparse
import collections
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import torch
from PIL import Image

from oct import (CLASSES, PRIMARY, ROOT, RUNS, SCRATCH, as_tensors, device_for, evaluate_one,
                 load_ckpt, preprocess, read_data, scores)

DISPLAY = {'baseline': 'Plain CNN (baseline)',
           'resnet18': 'ResNet-18',
           'mobilenet_v2': 'MobileNetV2',
           'efficientnet_b0': 'EfficientNet-B0',
           'plain_deep': 'Plain CNN, 12 conv',
           'residual': 'Residual CNN, 12 conv',
           'resnet_weight': 'ResNet-18 + class weighting',
           'resnet_augment': 'ResNet-18 + augmentation',
           'resnet_28': 'ResNet-18 at 28 x 28'}
STRATEGY = {'plain': 'scratch', 'plain_deep': 'scratch', 'residual': 'scratch'}


def savefig(fig, path):
    fig.savefig(path, dpi=155, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def timing(net, x, dev):
    """Median time of one forward pass with batch size 1 (after 10 warm-up passes)."""
    def sync():
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        if dev.type == 'mps':
            torch.mps.synchronize()
    with torch.inference_mode():
        for _ in range(10):
            net(x)
        sync()
        ms = []
        for _ in range(40):
            t = time.perf_counter()
            net(x)
            sync()
            ms.append((time.perf_counter() - t) * 1e3)
    return float(np.median(ms))


def confusion_plot(cm, title, path):
    fig, ax = plt.subplots(figsize=(5.5, 4.4))
    a = np.asarray(cm)
    im = ax.imshow(a, cmap='Blues', vmin=0)
    for i, j in np.ndindex(a.shape):
        ax.text(j, i, a[i, j], ha='center', va='center', color='white' if a[i, j] > a.max() * .55 else '#111827')
    ax.set(xticks=range(4), yticks=range(4), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel='Predicted label', ylabel='True label', title=title)
    fig.colorbar(im, ax=ax, shrink=.8)
    savefig(fig, path)


def learning_plot(run, cfg, history, path):
    """Loss (left) and validation macro-F1 (right) per epoch; dashed line = start of fine-tuning."""
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.1))
    xs = np.arange(1, len(history) + 1)
    ax[0].plot(xs, [e['train_loss'] for e in history], marker='o', ms=3,
               label='Train (weighted)' if cfg['weighted'] else 'Train')
    ax[0].plot(xs, [e['val_loss'] for e in history], marker='o', ms=3,
               label='Validation (unweighted)' if cfg['weighted'] else 'Validation')
    ax[0].set(title='Cross-entropy loss', xlabel='Epoch')
    ax[0].legend(fontsize=8)
    ax[1].plot(xs, [e['val_f1'] for e in history], marker='o', ms=3, color='#037a78')
    ax[1].set(title='Validation macro-F1', ylim=(0, 1), xlabel='Epoch')
    for a in ax:
        a.grid(alpha=.17)
        a.xaxis.set_major_locator(MaxNLocator(integer=True))
        if cfg['family'] not in SCRATCH:
            a.axvline(cfg['plan'][0][1] + .5, color='#64748b', linestyle='--', linewidth=1)
    fig.suptitle(DISPLAY[run], weight='bold', y=1.04)
    savefig(fig, path)


def image_hash(im):
    return hashlib.blake2b(im.tobytes(), digest_size=16).digest()


def audit(data):
    """Exact-duplicate checks inside and across the official splits."""
    output, seen = {}, {}
    for s, (x, y) in data.items():
        ids = [image_hash(im) for im in x]
        labels_per_image = collections.defaultdict(set)
        for k, label in zip(ids, y):
            labels_per_image[k].add(int(label))
        seen[s] = set(labels_per_image)
        output[s] = {'samples': len(y), 'class_counts': np.bincount(y, minlength=4).tolist(),
                     'exact_extra_copies': len(ids) - len(labels_per_image),
                     'duplicate_hashes_with_conflicting_labels': sum(len(v) > 1 for v in labels_per_image.values()),
                     'constant_images': int(np.count_nonzero(x.min((1, 2)) == x.max((1, 2))))}
    output['cross_split_exact_unique_hashes'] = {f'{a}:{b}': len(seen[a] & seen[b])
                                                 for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]}
    return output


def example_grid(x, y, p, probs, out):
    """First correct and first wrong test prediction per class (chosen mechanically, not cherry-picked)."""
    groups = []
    for label in range(4):
        hits = np.flatnonzero((y == label) & (p == label))
        errors = np.flatnonzero((y == label) & (p != label))
        if len(hits):
            groups.append((int(hits[0]), True))
        if len(errors):
            groups.append((int(errors[0]), False))
    groups = [g for g in groups if g[1]] + [g for g in groups if not g[1]]
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.7))
    result = []
    for j, ax in enumerate(axes.flat):
        ax.axis('off')
        if j >= len(groups):
            continue
        i, correct = groups[j]
        ax.imshow(x[i], cmap='gray', vmin=0, vmax=255, interpolation='nearest')
        ax.set_title(f'#{i} · {CLASSES[y[i]]} → {CLASSES[p[i]]}\nscore {probs[i, p[i]]:.1%}',
                     color='#166534' if correct else '#9f1239', fontsize=9)
        result.append({'test_index': i, 'label': int(y[i]), 'pred': int(p[i]), 'correct': correct,
                       'score': float(probs[i, p[i]])})
    fig.suptitle('Held-out OCTMNIST test images | true → predicted', weight='bold')
    savefig(fig, out / 'predictions.png')
    (out / 'example_predictions.json').write_text(json.dumps(result, indent=2) + '\n')
    # The live demo uses a fixed, unfiltered test image (index 0).
    Image.fromarray(x[0]).save(out / 'oct_test_0000.png')


def run(args):
    # Refuse to open the test split before every planned run is finished.
    for name in RUNS:
        for filename in ('run.json', 'best.pt', 'history.json'):
            if not (args.runs / name / filename).exists():
                raise SystemExit(f'Finish {name}/{filename} before opening the test set.')
    dev = device_for(args.device, args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    sizes = sorted({size for _, size, _, _ in RUNS.values()} | {28})
    datasets = {size: read_data(size, args.data, include_test=True) for size in sizes}
    for size in sizes:
        for s in ('train', 'val', 'test'):
            assert np.array_equal(datasets[sizes[0]][s][1], datasets[size][s][1]), f'{s} label order differs'

    # Data audit (28 x 28 hashes) + check that the 28 and 64 files show the same images.
    da = audit(datasets[28])
    if 64 in datasets:
        da['native_resolution_alignment_spot_check'] = {}
        for s in ('train', 'val', 'test'):
            xa, xb = datasets[28][s][0], datasets[64][s][0]
            values = []
            for i in np.random.default_rng(123).choice(len(xa), 64, replace=False):
                resized = np.array(Image.fromarray(xb[i]).resize((28, 28), Image.Resampling.BILINEAR))
                if np.std(xa[i]) and np.std(resized):
                    values.append(float(np.corrcoef(xa[i].ravel(), resized.ravel())[0, 1]))
            da['native_resolution_alignment_spot_check'][s] = {
                'nonconstant_pairs': len(values), 'median_pearson_r': float(np.median(values)),
                'min_pearson_r': float(np.min(values))}

    # All runs must have used the same training and validation images.
    ref = dict(np.load(args.runs / 'baseline' / 'used_indices.npz', allow_pickle=False))
    for n in RUNS:
        with np.load(args.runs / n / 'used_indices.npz', allow_pickle=False) as ix:
            assert np.array_equal(ref['train'], ix['train']) and np.array_equal(ref['val'], ix['val']), n
    prior = {image_hash(im) for im in datasets[28]['train'][0][ref['train']]}
    prior.update(image_hash(im) for im in datasets[28]['val'][0])
    nonoverlap = np.asarray([image_hash(im) not in prior for im in datasets[28]['test'][0]], dtype=bool)
    da['test_images_exactly_matching_selected_train_or_validation'] = int((~nonoverlap).sum())
    (args.out / 'dataset_audit.json').write_text(json.dumps(da, indent=2) + '\n')

    # The demo model is chosen from validation results only, before any test prediction.
    val_f1 = {n: torch.load(args.runs / n / 'best.pt', map_location='cpu', weights_only=True)['validation']['macro_f1']
              for n in PRIMARY}
    best_demo = max(PRIMARY, key=lambda n: val_f1[n])

    leaderboard = {}
    for name in RUNS:
        d = args.runs / name
        net, ckpt = load_ckpt(d / 'best.pt', dev)
        cfg = json.loads((d / 'run.json').read_text())
        history = json.loads((d / 'history.json').read_text())
        x, y = datasets[cfg['size']]['test']
        tx, ty = as_tensors(x, y)
        m, logits = evaluate_one(net, tx, ty, cfg['family'], cfg['stats'], dev, cfg['batch'])
        probs = logits.softmax(1).numpy()
        pred = probs.argmax(1)
        latency = timing(net, preprocess(tx[:1], cfg['family'], cfg['stats'], dev), dev)
        stages = {}
        for stage, _, _ in cfg['plan']:
            best_epoch = max((e for e in history if e['stage'] == stage), key=lambda e: e['val_f1'])
            stages[stage] = {'macro_f1': best_epoch['val_f1'], 'epoch': best_epoch['epoch']}
        row = {'display': DISPLAY[name], 'macro_f1': m['macro_f1'], 'accuracy': m['accuracy'], 'test_loss': m['loss'],
               'validation_f1': ckpt['validation']['macro_f1'], 'size': cfg['size'],
               'strategy': STRATEGY.get(cfg['family'], 'frozen + finetune'),
               'params': sum(p.numel() for p in net.parameters()), 'file_bytes': (d / 'best.pt').stat().st_size,
               'latency_ms': latency, 'latency_device': str(dev), 'latency_threads': args.threads,
               'validation_stages': stages, 'selected_stage': ckpt['stage'], 'selected_epoch': ckpt['epoch'],
               'config': cfg, **{k: m[k] for k in ('precision', 'recall', 'f1', 'support', 'confusion')}}
        if not nonoverlap.all() and np.any(nonoverlap) and len(set(y[nonoverlap])) == 4:
            row['nonoverlap_sensitivity'] = scores(y[nonoverlap], pred[nonoverlap])
        leaderboard[name] = row
        with (args.out / f'test_predictions_{name}.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['octmnist_test_index', 'true', 'predicted', *CLASSES])
            w.writerows((i, int(t), int(q), *map(float, pr)) for i, (t, q, pr) in enumerate(zip(y, pred, probs)))
        confusion_plot(m['confusion'], DISPLAY[name], args.out / f'confusion_{name}.png')
        learning_plot(name, cfg, history, args.out / f'curves_{name}.png')
        if name == best_demo:
            example_grid(x, y, pred, probs, args.out)
        print(f"{name:16s} test macro-F1 {m['macro_f1']:.4f}  accuracy {m['accuracy']:.4f}", flush=True)

    with (args.out / 'metrics.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['run', 'model', 'resolution', 'strategy', 'selected_stage', 'validation_macro_f1',
                    'test_accuracy', 'test_macro_f1',
                    *[f'precision_{c}' for c in CLASSES], *[f'recall_{c}' for c in CLASSES],
                    *[f'f1_{c}' for c in CLASSES], 'parameters', 'checkpoint_bytes', 'latency_ms',
                    'training_minutes'])
        for n, r in leaderboard.items():
            w.writerow([n, r['display'], r['size'], r['strategy'], r['selected_stage'], r['validation_f1'],
                        r['accuracy'], r['macro_f1'], *r['precision'], *r['recall'], *r['f1'],
                        r['params'], r['file_bytes'], r['latency_ms'], r['config'].get('training_minutes')])
    cpu = platform.processor()
    if Path('/proc/cpuinfo').exists():
        cpu = next((s.split(':', 1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                    if s.startswith('model name')), cpu)
    (args.out / 'summary.json').write_text(json.dumps(
        {'models': leaderboard, 'demo_model': best_demo, 'platform': platform.platform(), 'cpu': cpu,
         'torch': str(torch.__version__), 'test_sample': 0, 'test_count': len(datasets[28]['test'][1])},
        indent=2) + '\n')
    print('Final summary:', args.out / 'summary.json', '| demo model:', best_demo, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=ROOT / 'data')
    p.add_argument('--runs', type=Path, default=ROOT / 'runs')
    p.add_argument('--out', type=Path, default=ROOT / 'results')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--device', choices=['cpu', 'mps', 'cuda'], default='cpu')
    run(p.parse_args())
