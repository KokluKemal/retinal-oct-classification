"""Dataset exploration and preprocessing check (run before training).

Uses training images only for the pictures; test labels are only counted.
Writes results/data_summary.json, results/class_distribution.png,
results/examples_per_class.png and results/preprocessing_check.png.

Usage:  python explore.py
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from oct import CLASSES, ROOT, preprocess, read_data

COLORS = ['#1f4e79', '#037a78', '#c2410c', '#64748b']


def savefig(fig, path):
    fig.savefig(path, dpi=155, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    d28 = read_data(28, args.data, include_test=True)
    d64 = read_data(64, args.data, include_test=True)

    # 1) Numbers: split sizes, class counts, image shape and training-set intensity.
    xt = d64['train'][0]
    summary = {'image_shape': {'28': list(d28['train'][0].shape[1:]), '64': list(xt.shape[1:])},
               'dtype': str(xt.dtype), 'classes': CLASSES,
               'train_pixel_mean_64': float(xt.mean() / 255), 'train_pixel_std_64': float(xt.std() / 255),
               'splits': {}}
    for s in ('train', 'val', 'test'):
        counts = np.bincount(d64[s][1], minlength=4)
        summary['splits'][s] = {'samples': int(counts.sum()), 'class_counts': counts.tolist(),
                                'class_percent': (100 * counts / counts.sum()).round(1).tolist()}
    (args.out / 'data_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary['splits'], indent=2))

    # 2) Class distribution per split (train and validation are imbalanced, test is balanced).
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, s in zip(axes, ('train', 'val', 'test')):
        counts = summary['splits'][s]['class_counts']
        bars = ax.bar(CLASSES, counts, color=COLORS)
        for b, c, pct in zip(bars, counts, summary['splits'][s]['class_percent']):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f'{c:,}\n{pct}%', ha='center', va='bottom', fontsize=8)
        ax.set_title(f'{s} ({sum(counts):,} images)')
        ax.set_ylim(0, max(counts) * 1.28)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('OCTMNIST class distribution per official split', weight='bold', y=1.06)
    savefig(fig, args.out / 'class_distribution.png')

    # 3) Five random training images per class at 64 x 64.
    rng = np.random.default_rng(0)
    y = d64['train'][1]
    fig, axes = plt.subplots(4, 5, figsize=(7.5, 6.4))
    for row, label in enumerate(range(4)):
        for col, i in enumerate(rng.choice(np.flatnonzero(y == label), 5, replace=False)):
            ax = axes[row, col]
            ax.imshow(xt[i], cmap='gray', vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(CLASSES[label], fontsize=11, weight='bold')
    fig.suptitle('Training examples per class (64 x 64)', weight='bold')
    savefig(fig, args.out / 'examples_per_class.png')

    # 4) Preprocessing check: the same training images at 28 x 28, at 64 x 64, and after
    #    training augmentation (flip + brightness), converted back to pixels for display.
    picks = [int(np.flatnonzero(y == label)[0]) for label in range(4)]
    torch.manual_seed(1)
    raw = torch.from_numpy(xt[picks])
    stats = [float(xt.mean() / 255), float(xt.std() / 255)]
    augmented = preprocess(raw, 'plain', stats, torch.device('cpu'), aug=True)
    augmented = (augmented[:, 0] * stats[1] + stats[0]).clamp(0, 1).numpy()
    fig, axes = plt.subplots(3, 4, figsize=(7.5, 6))
    rows = [('28 x 28', [d28['train'][0][i] / 255 for i in picks]),
            ('64 x 64 (model input)', [xt[i] / 255 for i in picks]),
            ('64 x 64 + augmentation', list(augmented))]
    for r, (title, images) in enumerate(rows):
        for c, im in enumerate(images):
            ax = axes[r, c]
            ax.imshow(im, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(CLASSES[c])
            if c == 0:
                ax.set_ylabel(title, fontsize=9)
    fig.suptitle('Preprocessing check on training images', weight='bold')
    savefig(fig, args.out / 'preprocessing_check.png')
    print('Figures written to', args.out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=ROOT / 'data')
    p.add_argument('--out', type=Path, default=ROOT / 'results')
    main(p.parse_args())
