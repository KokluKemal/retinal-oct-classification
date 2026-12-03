"""
evaluate.py - STEP 3: evaluation, comparison table and error analysis (workflow step 9)
=======================================================================================

    # during development: compare runs on the VALIDATION split (default)
    python evaluate.py --runs E1 E2 E3

    # ONCE at the end, after every choice was made with validation results:
    python evaluate.py --split test --runs E1 E6 T1b T2b T3b

Loads runs/<run>/best.pt for every run (no ImageNet download needed) and writes results/<split>/:
    comparison.csv          one row per model: weights, strategy, settings, parameters, checkpoint MB,
                            inference time, accuracy, macro-F1, per-class precision and recall
    <run>_confusion.png     confusion matrix (each row normalised = recall of that class) + counts
    <run>_examples.png      per class: the most confident CORRECT and the most confident WRONG predictions
    <run>_report.txt        classification report + the most confused class pairs
All models are timed in the same run, so the inference times come from the same hardware.
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader

import plotstyle as ps
from data import CLASS_NAMES, DEFAULT_ROOT, NUM_CLASSES, load_split, make_eval_transform
from metrics import compute_metrics, predict
from models import build_model, count_params

STRATEGY = {"scratch": "trained from scratch", "frozen": "frozen backbone (head only)",
            "finetune": "fine-tuned (head + last block)"}


def load_run(run_dir: str, device):
    ckpt = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu")
    cfg = ckpt["config"]
    model = build_model(ckpt["model"], dropout=cfg.get("dropout", 0.0), blocks=cfg.get("blocks", 2),
                        imagenet_weights=False)  # our own trained weights are loaded next
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


def make_loader(split: str, norm: dict, root: str, batch_size: int, workers: int, cache: dict):
    key = (split, norm["size"], norm["as_rgb"], tuple(norm["mean"]), norm.get("resize_to"))
    if key not in cache:
        ds = load_split(split, norm["size"], root, transform=make_eval_transform(norm), as_rgb=norm["as_rgb"])
        cache[key] = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                                pin_memory=torch.cuda.is_available())
    return cache[key]


@torch.no_grad()
def time_model(model, norm: dict, device, reps: int) -> tuple[float, float]:
    """(ms per image at batch size 1, images per second at batch size 128), after warm-up."""
    side = norm.get("resize_to") or norm["size"]
    ch = 3 if norm["as_rgb"] else 1

    def run(batch: int, n: int) -> float:
        x = torch.randn(batch, ch, side, side, device=device)
        for _ in range(5):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n

    latency_ms = run(1, reps) * 1000
    throughput = 128 / run(128, max(reps // 10, 3))
    return latency_ms, throughput


def plot_confusion(cm: np.ndarray, title: str, path: str) -> None:
    rec = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(rec, cmap=ps.SEQ_BLUE, vmin=0, vmax=1)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, f"{100 * rec[i, j]:.0f}%\n({cm[i, j]})", ha="center", va="center", fontsize=8,
                    color="white" if rec[i, j] > 0.55 else ps.TEXT)
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.set_title(title, loc="left", fontsize=10)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.savefig(path)
    plt.close(fig)


def plot_examples(imgs: np.ndarray, y: np.ndarray, probs: np.ndarray, title: str, path: str, k: int = 4) -> None:
    """Rows = true class. Left k columns: most confident correct. Right k columns: most confident wrong."""
    pred, conf = probs.argmax(1), probs.max(1)
    fig, axes = plt.subplots(NUM_CLASSES, 2 * k, figsize=(1.55 * 2 * k, 1.85 * NUM_CLASSES), squeeze=False)
    for c, name in enumerate(CLASS_NAMES):
        right = np.flatnonzero((y == c) & (pred == c))
        wrong = np.flatnonzero((y == c) & (pred != c))
        right = right[np.argsort(-conf[right])][:k]
        wrong = wrong[np.argsort(-conf[wrong])][:k]
        for j in range(2 * k):
            ax = axes[c, j]
            ax.set_xticks([])
            ax.set_yticks([])
            idx = right if j < k else wrong
            jj = j if j < k else j - k
            if jj >= len(idx):
                ax.axis("off")
                continue
            i = idx[jj]
            ax.imshow(imgs[i], cmap="gray", vmin=0, vmax=255)
            label = f"p={conf[i]:.2f}" if j < k else f"-> {CLASS_NAMES[pred[i]]} {conf[i]:.2f}"
            ax.set_title(label, fontsize=8, color=ps.TEXT if j < k else ps.ORANGE)
        axes[c, 0].set_ylabel(name, fontsize=11)
        axes[c, 0].axis("on")
    fig.text(0.25, 1.0, "correct (most confident)", ha="center", fontsize=10)
    fig.text(0.75, 1.0, "wrong (most confident) - predicted class", ha="center", fontsize=10, color=ps.ORANGE)
    fig.suptitle(title, y=1.05, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def confused_pairs(cm: np.ndarray, top: int = 4) -> list[str]:
    pairs = [(cm[i, j], i, j) for i in range(NUM_CLASSES) for j in range(NUM_CLASSES) if i != j and cm[i, j] > 0]
    return [f"{CLASS_NAMES[i]} predicted as {CLASS_NAMES[j]}: {n} images ({100 * n / cm[i].sum():.1f}% of {CLASS_NAMES[i]})"
            for n, i, j in sorted(pairs, reverse=True)[:top]]


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate trained runs and build the comparison table")
    p.add_argument("--runs", nargs="+", required=True, help="run names, e.g. E1 E2 T1b")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--out", default="results")
    p.add_argument("--root", default=DEFAULT_ROOT)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--timing-reps", type=int, default=50)
    p.add_argument("--k", type=int, default=4, help="examples per class in the correct/wrong figure")
    args = p.parse_args()

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    out_dir = os.path.join(args.out, args.split)
    os.makedirs(out_dir, exist_ok=True)
    if args.split == "test":
        print("=" * 78)
        print(" TEST SPLIT: final evaluation only. Do not change any model or setting after this.")
        print("=" * 78)

    cache, rows = {}, []
    for run in args.runs:
        model, ckpt = load_run(os.path.join(args.runs_dir, run), device)
        cfg, norm = ckpt["config"], ckpt["norm"]
        loader = make_loader(args.split, norm, args.root, args.batch_size, args.workers, cache)
        probs, y, _ = predict(model, loader, device, use_amp=device.type == "cuda")
        pred = probs.argmax(1)
        m = compute_metrics(y, pred)
        latency, throughput = time_model(model, norm, device, args.timing_reps)
        side = norm.get("resize_to") or norm["size"]
        tag = f"{run}: {ckpt['model']} ({ckpt['stage']}, {side}x{side}) - {args.split} macro-F1 {m['macro_f1']:.3f}"

        plot_confusion(m["cm"], tag, os.path.join(out_dir, f"{run}_confusion.png"))
        plot_examples(loader.dataset.imgs, y, probs, tag, os.path.join(out_dir, f"{run}_examples.png"), args.k)
        with open(os.path.join(out_dir, f"{run}_report.txt"), "w", encoding="utf-8") as f:
            f.write(tag + "\n\n" + classification_report(y, pred, labels=list(range(NUM_CLASSES)),
                                                         target_names=CLASS_NAMES, digits=3, zero_division=0))
            f.write("\nconfusion matrix (rows = true, columns = predicted, order " + ", ".join(CLASS_NAMES) + ")\n")
            f.write(np.array2string(m["cm"]) + "\n\nmost confused pairs:\n  " + "\n  ".join(confused_pairs(m["cm"])) + "\n")

        rows.append({
            "run": run, "model": ckpt["model"], "strategy": STRATEGY[ckpt["stage"]], "weights": cfg.get("weights", "-"),
            "input": f"{side}x{side}x{3 if norm['as_rgb'] else 1}", "class_weight": cfg.get("class_weight"),
            "aug": cfg.get("aug"), "trainable": cfg.get("trainable"), "best_epoch": ckpt["epoch"],
            "val_macro_f1_at_selection": round(ckpt["val_macro_f1"], 4),
            "params_M": round(count_params(model)[0] / 1e6, 2),
            "checkpoint_MB": round(os.path.getsize(os.path.join(args.runs_dir, run, "best.pt")) / 1e6, 1),
            "latency_ms_batch1": round(latency, 2), "throughput_img_per_s": round(throughput),
            "hardware": hw, "split": args.split, "n_images": len(y),
            "accuracy": round(m["acc"], 4), "macro_f1": round(m["macro_f1"], 4),
            **{f"recall_{c}": round(m[f"recall_{c}"], 4) for c in CLASS_NAMES},
            **{f"precision_{c}": round(m[f"precision_{c}"], 4) for c in CLASS_NAMES},
        })
        print(f"{tag} | acc {m['acc']:.3f} | " + " ".join(f"{c} {m[f'recall_{c}']:.2f}" for c in CLASS_NAMES)
              + f" | {latency:.1f} ms/img")

    with open(os.path.join(out_dir, "comparison.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    wr = max(6, max(len(r["run"]) for r in rows) + 2)
    print(f"\n{'run':<{wr}}{'model':<13}{'strategy':<32}{'input':<12}{'macro-F1':>9}{'acc':>7}"
          + "".join(f"{'R-' + c:>9}" for c in CLASS_NAMES) + f"{'params M':>10}{'ms/img':>8}")
    for r in rows:
        print(f"{r['run']:<{wr}}{r['model']:<13}{r['strategy']:<32}{r['input']:<12}{r['macro_f1']:>9.3f}{r['accuracy']:>7.3f}"
              + "".join(f"{r['recall_' + c]:>9.2f}" for c in CLASS_NAMES) + f"{r['params_M']:>10}{r['latency_ms_batch1']:>8}")
    print(f"\n(R- = recall per class | timed on {hw}) | saved to {out_dir}/")


if __name__ == "__main__":
    main()
