"""
demo.py - live demo: load a saved model and classify OCT images it has never seen (workflow step 10)
===================================================================================================

    python demo.py --ckpt runs/T1b/best.pt --images samples/*.png
    python demo.py --ckpt runs/T1b/best.pt --images samples/01_DME.png --feature-maps   # + what the first conv layer sees (week 3)

Prepare the sample images ONCE on a machine that has the dataset (they come from the test split,
so the model has never seen them); commit the samples/ folder so the demo laptop needs no data:
    python demo.py --ckpt runs/T1b/best.pt --export-samples samples --per-class 2 --wrong 2

Runs on CPU and needs no internet: only the checkpoint file and the images.
Any OCT image works too (it is centre-cropped to a square and resized like the training data).
"""
from __future__ import annotations

import argparse
import csv
import glob
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

import plotstyle as ps
from data import CLASS_NAMES, DEFAULT_ROOT, load_split, make_eval_transform
from models import build_model


def load_model(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt["config"]
    model = build_model(ckpt["model"], dropout=cfg.get("dropout", 0.0), blocks=cfg.get("blocks", 2),
                        imagenet_weights=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt


def preprocess(img: Image.Image, norm: dict) -> torch.Tensor:
    """Same steps as training: grey -> square centre crop -> model resolution -> (3 channels) -> normalise."""
    img = img.convert("L")
    w, h = img.size
    if w != h:
        s = min(w, h)
        img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    if img.size[0] != norm["size"]:
        img = img.resize((norm["size"], norm["size"]), Image.BILINEAR)
    if norm["as_rgb"]:
        img = img.convert("RGB")
    return make_eval_transform(norm)(img).unsqueeze(0)


def true_label_from_name(path: str):
    stem = os.path.splitext(os.path.basename(path))[0].lower()
    for name in CLASS_NAMES:
        if name.lower() in stem.split("_"):
            return name
    return None


@torch.no_grad()
def classify(model, norm, paths):
    results = []
    for path in paths:
        img = Image.open(path)
        probs = torch.softmax(model(preprocess(img, norm)), dim=1)[0].numpy()
        results.append((path, img.convert("L"), probs))
    return results


def show_predictions(results, out_path: str, show: bool) -> None:
    n = len(results)
    fig, axes = plt.subplots(n, 2, figsize=(7.2, 2.1 * n), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 1.6]})
    for (path, img, probs), (a_img, a_bar) in zip(results, axes):
        pred = int(probs.argmax())
        truth = true_label_from_name(path)
        a_img.imshow(img, cmap="gray")
        a_img.set_xticks([])
        a_img.set_yticks([])
        a_img.set_title(os.path.basename(path), fontsize=8, color=ps.TEXT_2)
        colors = [ps.BLUE if c == pred else "#c9c9c9" for c in range(len(CLASS_NAMES))]
        a_bar.barh(CLASS_NAMES, probs, color=colors, height=0.6)
        for c, p in enumerate(probs):
            if p > 0.75:   # long bar: label inside, white
                a_bar.text(p - 0.02, c, f"{100 * p:.1f}%", va="center", ha="right", fontsize=8, color="white")
            else:
                a_bar.text(p + 0.02, c, f"{100 * p:.1f}%", va="center", fontsize=8, color=ps.TEXT)
        a_bar.set_xlim(0, 1)
        a_bar.invert_yaxis()
        verdict = "" if truth is None else (f" | true: {truth} " + ("(correct)" if truth == CLASS_NAMES[pred] else "(WRONG)"))
        a_bar.set_title(f"prediction: {CLASS_NAMES[pred]}{verdict}", loc="left", fontsize=10)
        ps.style_axes(a_bar, grid_axis="x")
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"figure saved to {out_path}")
    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


@torch.no_grad()
def show_feature_maps(model, norm, path: str, out_path: str, show: bool, n: int = 16) -> None:
    """Outputs of the FIRST convolution layer for one image: each small map is one learned filter."""
    first_conv = next(m for m in model.modules() if isinstance(m, torch.nn.Conv2d))
    maps = {}

    def keep_output(module, inputs, output):  # store only; returning nothing leaves the forward pass unchanged
        maps["x"] = output[0].detach()

    handle = first_conv.register_forward_hook(keep_output)
    img = Image.open(path)
    model(preprocess(img, norm))
    handle.remove()
    fm = maps["x"][:n].numpy()
    cols = 8
    rows = int(np.ceil(len(fm) / cols))
    fig, axes = plt.subplots(rows + 1, cols, figsize=(1.4 * cols, 1.45 * (rows + 1)), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    axes[0, 0].imshow(img.convert("L"), cmap="gray")
    axes[0, 0].set_title("input", fontsize=8)
    for k, f in enumerate(fm):
        ax = axes[1 + k // cols, k % cols]
        ax.imshow(f, cmap="gray")
        ax.set_title(f"filter {k}", fontsize=7, color=ps.TEXT_2)
    fig.suptitle(f"First conv layer feature maps ({first_conv.out_channels} filters, first {len(fm)} shown)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"feature maps saved to {out_path}")
    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


@torch.no_grad()
def export_samples(model, norm, out_dir: str, root: str, split: str, per_class: int, wrong: int, seed: int = 0):
    """Saves unseen test images as PNG: per_class correctly classified images per class + the `wrong`
    most confident mistakes (useful to connect the live demo with the error analysis)."""
    raw = load_split(split, norm["size"], root)  # raw uint8 images for saving
    tf_ds = load_split(split, norm["size"], root, transform=make_eval_transform(norm), as_rgb=norm["as_rgb"])
    loader = torch.utils.data.DataLoader(tf_ds, batch_size=256, shuffle=False)
    probs = torch.cat([torch.softmax(model(x), 1) for x, _ in loader]).numpy()
    y = np.asarray(raw.labels).ravel()
    pred = probs.argmax(1)
    rng = np.random.default_rng(seed)
    chosen = []
    for c in range(len(CLASS_NAMES)):
        ok = np.flatnonzero((y == c) & (pred == c))
        chosen += [(i, "correct") for i in rng.choice(ok, min(per_class, len(ok)), replace=False)]
    bad = np.flatnonzero(pred != y)
    chosen += [(i, f"model error: predicted {CLASS_NAMES[pred[i]]}") for i in bad[np.argsort(-probs[bad].max(1))][:wrong]]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "labels.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "true_label", "note", f"{split}_index"])
        for k, (i, note) in enumerate(chosen, 1):
            name = f"{k:02d}_{CLASS_NAMES[y[i]]}.png"
            Image.fromarray(raw.imgs[i]).save(os.path.join(out_dir, name))
            w.writerow([name, CLASS_NAMES[y[i]], note, int(i)])
    print(f"{len(chosen)} images saved to {out_dir}/ (see labels.csv)")


def main() -> None:
    p = argparse.ArgumentParser(description="Classify OCT images with a trained model")
    p.add_argument("--ckpt", required=True, help="e.g. runs/T1b/best.pt")
    p.add_argument("--images", nargs="*", default=[], help="image files or patterns, e.g. samples/*.png")
    p.add_argument("--feature-maps", action="store_true", help="also show first-layer feature maps of the first image")
    p.add_argument("--save", default="demo_output.png")
    p.add_argument("--no-show", action="store_true", help="only save the figure, do not open a window")
    p.add_argument("--export-samples", metavar="DIR", default=None)
    p.add_argument("--per-class", type=int, default=2)
    p.add_argument("--wrong", type=int, default=2)
    p.add_argument("--split", default="test")
    p.add_argument("--root", default=DEFAULT_ROOT)
    args = p.parse_args()

    model, ckpt = load_model(args.ckpt)
    norm = ckpt["norm"]
    print(f"model: {ckpt['model']} ({ckpt['stage']}) | input {norm['size']}x{norm['size']} | "
          f"val macro-F1 {ckpt['val_macro_f1']:.3f} (epoch {ckpt['epoch']})")

    if args.export_samples:
        export_samples(model, norm, args.export_samples, args.root, args.split, args.per_class, args.wrong)
        return

    paths = sorted({f for pattern in args.images for f in glob.glob(pattern)})
    if not paths:
        raise SystemExit("no images found - give files with --images samples/*.png")
    results = classify(model, norm, paths)
    for path, _, probs in results:
        pred = int(probs.argmax())
        truth = true_label_from_name(path)
        mark = "" if truth is None else ("  correct" if truth == CLASS_NAMES[pred] else f"  WRONG (true {truth})")
        print(f"{os.path.basename(path):<18} -> {CLASS_NAMES[pred]:<7} {100 * probs[pred]:5.1f}%  | "
              + "  ".join(f"{c} {100 * q:4.1f}%" for c, q in zip(CLASS_NAMES, probs)) + mark)
    show_predictions(results, args.save, show=not args.no_show)
    if args.feature_maps:
        show_feature_maps(model, norm, paths[0], os.path.splitext(args.save)[0] + "_feature_maps.png",
                          show=not args.no_show)


if __name__ == "__main__":
    main()
