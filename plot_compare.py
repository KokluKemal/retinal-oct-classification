"""
plot_compare.py - figures that compare 2-3 runs (validation data only)
======================================================================

Training curves side by side (e.g. conventional vs residual CNN):
    python plot_compare.py --runs E1 E2 --out figures/plain_vs_residual.png

Per-class validation recall as grouped bars (e.g. effect of class weighting or resolution):
    python plot_compare.py --runs E2 E3 --bars --out figures/class_weighting.png
    python plot_compare.py --runs E4 E5 E6 --bars --out figures/resolution.png

At most 3 runs per figure (3 colour-blind-safe colours); --labels gives them readable names.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

import plotstyle as ps
from data import CLASS_NAMES


def read_csv(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def default_label(runs_dir: str, run: str) -> str:
    cfg = json.load(open(os.path.join(runs_dir, run, "config.json"), encoding="utf-8"))
    side = cfg.get("resize_to") or cfg["size"]
    return f"{run}: {cfg['model']}, {side}px"


def curves(runs, labels, runs_dir, title, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for run, label, color in zip(runs, labels, ps.SERIES):
        h = read_csv(os.path.join(runs_dir, run, "history.csv"))
        ep = [int(r["epoch"]) for r in h]
        a1.plot(ep, [float(r["train_loss"]) for r in h], color=color, label=f"{label} - train")
        a1.plot(ep, [float(r["val_loss"]) for r in h], color=color, linestyle="--", label=f"{label} - val")
        a2.plot(ep, [float(r["val_macro_f1"]) for r in h], color=color, label=label)
    a1.set_title("loss (solid = train, dashed = val)", loc="left")
    a2.set_title("validation macro-F1", loc="left")
    for ax in (a1, a2):
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(fontsize=8)
        ps.style_axes(ax, grid_axis="both")
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def bars(runs, labels, runs_dir, title, out):
    rows = {r["name"]: r for r in read_csv(os.path.join(runs_dir, "results.csv"))}
    missing = [r for r in runs if r not in rows]
    if missing:
        raise SystemExit(f"not in {runs_dir}/results.csv: {missing}")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    groups = CLASS_NAMES + ["macro-F1"]
    x = np.arange(len(groups))
    width = 0.8 / len(runs)
    for k, (run, label, color) in enumerate(zip(runs, labels, ps.SERIES)):
        vals = [float(rows[run][f"val_recall_{c}"]) for c in CLASS_NAMES] + [float(rows[run]["val_macro_f1"])]
        bs = ax.bar(x - 0.4 + width * (k + 0.5), vals, width - 0.03, color=color, label=label)
        for b, v in zip(bs, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=7, color=ps.TEXT_2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"recall {c}" for c in CLASS_NAMES] + ["macro-F1"])
    ax.set_ylim(0, 1.08)
    ax.set_title(title, loc="left", pad=26)
    ax.legend(ncol=len(runs), loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8)
    ps.style_axes(ax)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Compare 2-3 runs (validation results)")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--labels", nargs="+", default=None, help="readable names, same order as --runs")
    p.add_argument("--bars", action="store_true", help="per-class recall bars instead of curves")
    p.add_argument("--title", default=None)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if len(args.runs) > 3:
        p.error("at most 3 runs per figure")
    labels = args.labels or [default_label(args.runs_dir, r) for r in args.runs]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if args.bars:
        bars(args.runs, labels, args.runs_dir, args.title or "Validation recall per class", args.out)
    else:
        curves(args.runs, labels, args.runs_dir, args.title or "Training curves", args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
