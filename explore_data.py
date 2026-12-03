"""
explore_data.py - STEP 1: download OCTMNIST and explore it (workflow step 3)
============================================================================

    python explore_data.py --size 28      # quick first look
    python explore_data.py --size 128     # once more: the resolution the pretrained models use,
                                          # and a more reliable duplicate check

Prints a short report and saves everything to figures/data/:
    data_report_<size>.txt            the printed report (for the report appendix)
    class_distribution_<size>.csv     images per split and class
    class_distribution_<size>.png     train/val are imbalanced, test is balanced
    examples_<size>.png               8 raw examples per class
    augmentation_<size>.png           original + augmented versions (sanity check)
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import os
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

import plotstyle as ps
from data import (CLASS_NAMES, DEFAULT_ROOT, NUM_CLASSES, SIZES, compute_mean_std, get_class_weights,
                  get_loaders, load_split, npz_path, save_aug_preview, save_class_grid)

SPLITS = ("train", "val", "test")


class Tee:
    """Writes everything that is printed both to the console and to the report file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)

    def flush(self):
        for s in self.streams:
            s.flush()


def image_hashes(imgs: np.ndarray) -> list[bytes]:
    """A short fingerprint of every image; two images get the same fingerprint only if
    every pixel is identical."""
    return [hashlib.blake2b(im.tobytes(), digest_size=16).digest() for im in imgs]


def duplicate_check(splits: dict, labels: dict) -> None:
    hashes = {s: image_hashes(splits[s].imgs) for s in SPLITS}
    for s in SPLITS:
        extra = len(hashes[s]) - len(set(hashes[s]))
        print(f"  inside {s:<5}: {extra} images are exact copies of another {s} image")
    for a, b in (("val", "train"), ("test", "train"), ("test", "val")):
        seen = defaultdict(set)                       # fingerprint -> labels it has in split b
        for h, y in zip(hashes[b], labels[b]):
            seen[h].add(int(y))
        hits = [(h, int(y)) for h, y in zip(hashes[a], labels[a]) if h in seen]
        conflicts = sum(1 for h, y in hits if y not in seen[h])
        print(f"  {a:<5} images also in {b:<5}: {len(hits)}  (of which with a different label: {conflicts})")


def plot_distribution(counts: dict, size: int, path: str) -> str:
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(NUM_CLASSES)
    width = 0.26
    for k, (split, color) in enumerate(zip(SPLITS, ps.SERIES)):
        pct = 100 * counts[split] / counts[split].sum()
        bars = ax.bar(x + (k - 1) * (width + 0.02), pct, width, color=color,
                      label=f"{split} (n={counts[split].sum():,})")
        for b, p in zip(bars, pct):  # visible labels: the colours alone never carry the numbers
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{p:.0f}%",
                    ha="center", va="bottom", fontsize=8, color=ps.TEXT_2)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_ylabel("share of the split (%)")
    ax.set_ylim(0, max(100 * counts[s].max() / counts[s].sum() for s in SPLITS) + 8)
    ax.set_title(f"OCTMNIST class distribution per split ({size}x{size})", loc="left")
    ax.legend()
    ps.style_axes(ax)
    fig.savefig(path)
    plt.close(fig)
    return path


def loader_check(size: int, root: str) -> None:
    for pretrained in (False, True):
        train_dl, _, _, norm = get_loaders(size=size, aug=True, pretrained=pretrained, root=root, num_workers=0)
        x, y = next(iter(train_dl))
        mode = "pretrained (ImageNet)" if pretrained else "scratch"
        print(f"  {mode:<22} x {tuple(x.shape)} {x.dtype} | y {tuple(y.shape)} {y.dtype} | "
              f"batch mean {x.mean():.2f}, std {x.std():.2f} | "
              f"normalised with mean {[round(v, 3) for v in norm['mean']]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1: download OCTMNIST and explore it")
    parser.add_argument("--size", type=int, default=28, choices=SIZES)
    parser.add_argument("--root", default=DEFAULT_ROOT, help="folder of the .npz files (default ~/.medmnist)")
    parser.add_argument("--out", default=os.path.join("figures", "data"))
    parser.add_argument("--skip-loader-check", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    report = os.path.join(args.out, f"data_report_{args.size}.txt")
    with open(report, "w", encoding="utf-8") as f, contextlib.redirect_stdout(Tee(sys.stdout, f)):
        print(f"OCTMNIST {args.size}x{args.size}  |  file: {npz_path(args.size, args.root)}")
        splits = {s: load_split(s, args.size, args.root) for s in SPLITS}
        labels = {s: np.asarray(splits[s].labels).ravel() for s in SPLITS}

        print("\n1) Images")
        for s in SPLITS:
            im = splits[s].imgs
            print(f"  {s:<5} {len(im):>6} images | shape {im.shape[1:]} {im.dtype} | pixels {im.min()}-{im.max()}")

        print("\n2) Labels")
        for s in SPLITS:
            ok_len = len(labels[s]) == len(splits[s].imgs)
            bad = np.setdiff1d(np.unique(labels[s]), np.arange(NUM_CLASSES))
            print(f"  {s:<5} one label per image: {'yes' if ok_len else 'NO'} | "
                  f"values outside 0-{NUM_CLASSES - 1}: {bad.tolist() if bad.size else 'none'}")

        print("\n3) Class distribution")
        counts = {s: np.bincount(labels[s], minlength=NUM_CLASSES) for s in SPLITS}
        print(f"  {'class':<8}" + "".join(f"{s:>18}" for s in SPLITS))
        rows = []
        for c, name in enumerate(CLASS_NAMES):
            cells = [f"{counts[s][c]:>8} ({100 * counts[s][c] / counts[s].sum():5.1f}%)" for s in SPLITS]
            print(f"  {name:<8}" + "".join(f"{cell:>18}" for cell in cells))
            rows.append([name] + [int(counts[s][c]) for s in SPLITS])
        print(f"  {'total':<8}" + "".join(f"{counts[s].sum():>18}" for s in SPLITS))
        csv_path = os.path.join(args.out, f"class_distribution_{args.size}.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as fc:
            w = csv.writer(fc)
            w.writerow(["class"] + list(SPLITS))
            w.writerows(rows)

        print("\n4) Training pixel statistics (0-1 scale, 2,000 random train images)")
        m, s = compute_mean_std(splits["train"].imgs)
        print(f"  mean {m:.4f} | std {s:.4f}   (scratch models are normalised with these)")

        print("\n5) Balanced class weights from TRAIN labels")
        w = get_class_weights(labels["train"])
        print("  " + "  ".join(f"{n}={v:.2f}" for n, v in zip(CLASS_NAMES, w.tolist())))

        print("\n6) Exact duplicates (identical pixels at this resolution)")
        duplicate_check(splits, labels)

        print("\n7) Figures")
        print("  " + plot_distribution(counts, args.size, os.path.join(args.out, f"class_distribution_{args.size}.png")))
        print("  " + save_class_grid(splits["train"], os.path.join(args.out, f"examples_{args.size}.png")))
        print("  " + save_aug_preview(splits["train"], os.path.join(args.out, f"augmentation_{args.size}.png")))

        if not args.skip_loader_check:
            print("\n8) DataLoader check (one augmented training batch)")
            loader_check(args.size, args.root)

        print(f"\nReport saved to {report}")


if __name__ == "__main__":  # required on Windows when DataLoader workers are used
    main()
