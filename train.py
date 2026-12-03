"""
train.py - STEP 2: train ONE model (one experiment = one run)
=============================================================

Scratch CNNs:
    python train.py --name E1 --model plain    --size 28
    python train.py --name E2 --model residual --size 28
    python train.py --name E3 --model residual --size 28 --class-weight
Transfer learning, two stages (stage b starts from the best checkpoint of stage a):
    python train.py --name T1a --model resnet50 --size 128 --stage frozen   --class-weight --aug
    python train.py --name T1b --model resnet50 --size 128 --stage finetune --class-weight --aug --init-from runs/T1a/best.pt

Every run writes runs/<name>/
    config.json   every setting of the run (written at the start)
    history.csv   one row per epoch: train loss/acc, val loss/acc/macro-F1, val recall per class, lr
    best.pt       weights of the epoch with the best VALIDATION macro-F1 + settings + preprocessing
    curves.png    training curves
    summary.json  the run's row of the experiment log
and rebuilds runs/results.csv (one row per run folder = the experiment log of the project).

Rules built in: checkpoint and early stopping use validation macro-F1 (fixed in advance);
the TEST split is never used here - only `evaluate.py --split test` touches it.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
import torch
import torch.nn as nn

import plotstyle as ps
from collect_results import collect_results
from data import CLASS_NAMES, DEFAULT_ROOT, SIZES, get_class_weights, get_loaders
from metrics import compute_metrics, predict
from models import (MODEL_NAMES, PRETRAINED, PRETRAINED_SPECS, SCRATCH, build_model, count_params,
                    freeze_bn_of_frozen_layers, set_trainable)

# Defaults per stage: scratch / frozen-backbone / fine-tuning
DEFAULT_EPOCHS = {"scratch": 30, "frozen": 5, "finetune": 10}
DEFAULT_LR = {"scratch": 1e-3, "frozen": 1e-3, "finetune": 1e-4}  # fine-tuning: 10x smaller


def parse_args():
    p = argparse.ArgumentParser(description="Train one model on OCTMNIST")
    p.add_argument("--name", required=True, help="run id, e.g. E1, E2, T1a ... -> runs/<name>/")
    p.add_argument("--model", required=True, choices=MODEL_NAMES)
    p.add_argument("--size", type=int, default=28, choices=SIZES, help="input resolution")
    p.add_argument("--stage", choices=["scratch", "frozen", "finetune"], default=None,
                   help="scratch models: scratch (default) | pretrained models: frozen or finetune (required)")
    p.add_argument("--init-from", default=None, help="finetune: checkpoint of the frozen stage (runs/T1a/best.pt)")
    p.add_argument("--class-weight", action="store_true", help="weighted CrossEntropyLoss (balanced weights)")
    p.add_argument("--aug", action="store_true", help="random augmentation on the TRAIN split")
    p.add_argument("--dropout", type=float, default=0.0, help="dropout before the last Linear layer")
    p.add_argument("--blocks", type=int, default=2, help="scratch models: blocks per stage (2 -> 13 conv layers)")
    p.add_argument("--epochs", type=int, default=None, help="max epochs (default 30 / 5 / 10 per stage)")
    p.add_argument("--patience", type=int, default=5, help="early stopping: epochs without val macro-F1 gain")
    p.add_argument("--lr", type=float, default=None, help="learning rate (default 1e-3 / 1e-3 / 1e-4 per stage)")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=None, help="DataLoader workers (default: 0 on Windows, 2 otherwise)")
    p.add_argument("--resize-to", type=int, default=None, help="optional: resize images, e.g. --size 28 --resize-to 128")
    p.add_argument("--root", default=DEFAULT_ROOT, help="folder of the .npz files")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--who", default=os.environ.get("RUN_BY", ""), help="who ran it (for the contribution table)")
    p.add_argument("--no-amp", action="store_true", help="disable mixed precision on GPU")
    # testing only
    p.add_argument("--limit-batches", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--no-imagenet-download", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.stage is None:
        if args.model in PRETRAINED:
            p.error("pretrained models need --stage frozen or --stage finetune")
        args.stage = "scratch"
    if args.model in SCRATCH and args.stage != "scratch":
        p.error("plain/residual are trained from scratch: use --stage scratch (or leave it out)")
    if args.model in PRETRAINED and args.stage == "scratch":
        p.error("for vgg16/resnet50/densenet121 use --stage frozen or --stage finetune")
    if args.init_from and args.stage != "finetune":
        p.error("--init-from is only used with --stage finetune")
    args.epochs = args.epochs or DEFAULT_EPOCHS[args.stage]
    args.lr = args.lr or DEFAULT_LR[args.stage]
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_scaler(use_amp: bool):
    if not use_amp:
        return None
    try:
        return torch.amp.GradScaler("cuda")
    except (AttributeError, TypeError):  # older PyTorch
        return torch.cuda.amp.GradScaler()


def plot_curves(hist: list[dict], best_epoch: int, title: str, path: str) -> None:
    ep = [h["epoch"] for h in hist]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    a1.plot(ep, [h["train_loss"] for h in hist], color=ps.BLUE, label="train")
    a1.plot(ep, [h["val_loss"] for h in hist], color=ps.ORANGE, label="val")
    a1.set_title("loss", loc="left")
    a2.plot(ep, [h["train_acc"] for h in hist], color=ps.BLUE, label="train accuracy")
    a2.plot(ep, [h["val_acc"] for h in hist], color=ps.ORANGE, label="val accuracy")
    a2.plot(ep, [h["val_macro_f1"] for h in hist], color=ps.AQUA, label="val macro-F1")
    a2.set_title("accuracy / macro-F1", loc="left")
    for ax in (a1, a2):
        ax.axvline(best_epoch, color=ps.TEXT_2, linestyle=":", linewidth=1)
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend()
        ps.style_axes(ax, grid_axis="both")
    a2.text(best_epoch, a2.get_ylim()[0], " best", color=ps.TEXT_2, fontsize=8, va="bottom")
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    torch.backends.cudnn.benchmark = True  # faster convolutions (tiny run-to-run differences possible)

    run_dir = os.path.join(args.out_dir, args.name)
    os.makedirs(run_dir, exist_ok=True)
    pretrained = args.model in PRETRAINED

    # ---- data
    train_dl, val_dl, _, norm = get_loaders(size=args.size, batch_size=args.batch_size, aug=args.aug,
                                            pretrained=pretrained, root=args.root, resize_to=args.resize_to,
                                            num_workers=args.workers, seed=args.seed)

    # ---- model
    model = build_model(args.model, dropout=args.dropout, blocks=args.blocks,
                        imagenet_weights=pretrained and not args.no_imagenet_download)
    if args.init_from:  # fine-tuning starts from the frozen-stage result (trained head)
        ckpt = torch.load(args.init_from, map_location="cpu")
        if ckpt["model"] != args.model:
            raise SystemExit(f"--init-from is a {ckpt['model']} checkpoint, not {args.model}")
        model.load_state_dict(ckpt["state_dict"])
    trainable = set_trainable(model, args.model, args.stage)
    model.to(device)
    n_total, n_train = count_params(model)

    # ---- loss / optimiser / scheduler
    weights = get_class_weights(train_dl.dataset.labels) if args.class_weight else None
    criterion = nn.CrossEntropyLoss(weight=weights.to(device) if weights is not None else None)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                 lr=args.lr, weight_decay=args.weight_decay)
    # halve the learning rate when val macro-F1 stops improving for 2 epochs
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    scaler = make_scaler(use_amp)

    config = {**vars(args), "device": device.type, "amp": use_amp, "trainable": trainable,
              "params_total": n_total, "params_trainable": n_train, "norm": norm,
              "init": "ImageNet-1K (torchvision)" if pretrained else "random (scratch)",
              "weights": PRETRAINED_SPECS[args.model]["weights"] if pretrained else "-",
              "class_weights": weights.tolist() if weights is not None else None,
              "optimizer": "Adam", "scheduler": "ReduceLROnPlateau(max, factor 0.5, patience 2)",
              "loss": "CrossEntropyLoss" + (" (class-weighted)" if weights is not None else "")}
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(f"Run {args.name}: {args.model} | stage {args.stage} | {args.size}x{args.size} | device {device.type}"
          f"{' + AMP' if use_amp else ''}")
    print(f"  trainable: {trainable} | params {n_total / 1e6:.2f} M total, {n_train / 1e6:.2f} M trainable")
    print(f"  class weight: {'on ' + str([round(w, 2) for w in weights.tolist()]) if weights is not None else 'off'}"
          f" | aug: {'on' if args.aug else 'off'} | lr {args.lr} | batch {args.batch_size} | max epochs {args.epochs}")

    hist, best_f1, best_epoch, bad, t_start = [], -1.0, 0, 0, time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        freeze_bn_of_frozen_layers(model)  # frozen BatchNorm layers keep their ImageNet statistics
        loss_sum, correct, n = 0.0, 0, 0
        for b, (x, y) in enumerate(train_dl):
            if args.limit_batches and b >= args.limit_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits.float(), y)
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)

        probs, y_val, val_loss = predict(model, val_dl, device, use_amp, criterion, args.limit_batches)
        m = compute_metrics(y_val, probs.argmax(1))
        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step(m["macro_f1"])
        row = {"epoch": epoch, "lr": lr_now, "train_loss": loss_sum / n, "train_acc": correct / n,
               "val_loss": val_loss, "val_acc": m["acc"], "val_macro_f1": m["macro_f1"],
               **{f"val_recall_{c}": m[f"recall_{c}"] for c in CLASS_NAMES},
               "seconds": round(time.time() - t0, 1)}
        hist.append(row)

        improved = m["macro_f1"] > best_f1
        if improved:
            best_f1, best_epoch, bad, best_row = m["macro_f1"], epoch, 0, row
            torch.save({"model": args.model, "stage": args.stage, "state_dict": model.state_dict(),
                        "norm": norm, "config": config, "epoch": epoch, "val_macro_f1": m["macro_f1"],
                        "val_acc": m["acc"], "class_names": CLASS_NAMES}, os.path.join(run_dir, "best.pt"))
        else:
            bad += 1
        recalls = " ".join(f"{c} {m[f'recall_{c}']:.2f}" for c in CLASS_NAMES)
        print(f"epoch {epoch:>2}/{args.epochs} | train loss {row['train_loss']:.3f} acc {row['train_acc']:.3f} | "
              f"val loss {val_loss:.3f} acc {m['acc']:.3f} macro-F1 {m['macro_f1']:.3f} | recall {recalls} | "
              f"lr {lr_now:.0e} | {row['seconds']:.0f}s{'  <- best' if improved else ''}", flush=True)

        with open(os.path.join(run_dir, "history.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(hist[0].keys()))
            w.writeheader()
            w.writerows(hist)
        if bad >= args.patience:
            print(f"early stopping: no val macro-F1 improvement for {args.patience} epochs")
            break

    title = (f"{args.name}: {args.model} ({args.stage}), {args.size}x{args.size}, "
             f"class weight {'on' if args.class_weight else 'off'}, aug {'on' if args.aug else 'off'}")
    plot_curves(hist, best_epoch, title, os.path.join(run_dir, "curves.png"))
    minutes = (time.time() - t_start) / 60
    summary = {
        "name": args.name, "who": args.who, "model": args.model, "stage": args.stage,
        "init": "ImageNet" if pretrained else "scratch", "weights": config["weights"], "size": args.size,
        "class_weight": args.class_weight, "aug": args.aug, "dropout": args.dropout,
        "blocks": args.blocks if args.model in SCRATCH else "-", "trainable": trainable, "optimizer": "Adam",
        "lr": args.lr, "weight_decay": args.weight_decay, "batch_size": args.batch_size,
        "epochs_run": len(hist), "max_epochs": args.epochs, "patience": args.patience, "best_epoch": best_epoch,
        "val_macro_f1": round(best_f1, 4), "val_acc": round(best_row["val_acc"], 4),
        **{f"val_recall_{c}": round(best_row[f"val_recall_{c}"], 4) for c in CLASS_NAMES},
        "params_total": n_total, "params_trainable": n_train, "seed": args.seed, "minutes": round(minutes, 1),
        "device": device.type, "date": datetime.now().strftime("%Y-%m-%d %H:%M")}
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    collect_results(args.out_dir)  # runs/results.csv = one row per run folder
    print(f"done in {minutes:.1f} min | best epoch {best_epoch} | val macro-F1 {best_f1:.4f} | saved to {run_dir}/")


if __name__ == "__main__":  # required on Windows when DataLoader workers are used
    main()
