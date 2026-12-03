"""
data.py - OCTMNIST data layer (every other script imports from here)
====================================================================

1. Downloads OCTMNIST at the requested resolution from Zenodo (only OCTMNIST) into
   ~/.medmnist, i.e. outside the repository, so the data never ends up in Git.
2. Uses the official splits: train 97,477 / val 10,832 / test 1,000 images.
3. Normalisation - statistics come from the TRAIN split only, never from val/test:
     scratch models    -> 1 channel, mean/std of the training images
     pretrained models -> the grey image is copied to 3 channels and normalised with the
                          ImageNet mean/std, because that is the input the ImageNet weights expect
4. Random augmentation is applied to the TRAIN split only.
5. 'Balanced' class weights for the weighted loss.

    from data import get_loaders, get_class_weights, CLASS_NAMES
    train_dl, val_dl, test_dl, norm = get_loaders(size=28, aug=True)                    # scratch CNNs
    train_dl, val_dl, test_dl, norm = get_loaders(size=128, aug=True, pretrained=True)  # VGG16 / ResNet-50 / DenseNet-121
    weights = get_class_weights(train_dl.dataset.labels)   # one weight per class, order = CLASS_NAMES

    x, y = next(iter(train_dl))   # x: (B, 1 or 3, H, W) float32, y: (B,) int64
    test_dl.dataset.imgs          # raw uint8 test images (N, H, W), for error-analysis figures

RAM needed for the training images (uint8): 28 -> 0.08 GB | 64 -> 0.4 GB | 128 -> 1.6 GB | 224 -> 4.9 GB
"""
from __future__ import annotations

import os
import zipfile

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
from medmnist import OCTMNIST
from medmnist.info import DEFAULT_ROOT

CLASS_NAMES = ["CNV", "DME", "Drusen", "Normal"]  # labels 0, 1, 2, 3 (same order as medmnist)
NUM_CLASSES = len(CLASS_NAMES)
SIZES = (28, 64, 128, 224)                         # native MedMNIST+ resolutions

# Statistics of ImageNet-1K. Every torchvision model pretrained on ImageNet expects inputs
# normalised with exactly these values (3 channels, RGB order).
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# --------------------------------------------------------------------------- download / load

def npz_path(size: int, root: str = DEFAULT_ROOT) -> str:
    """28 -> octmnist.npz, 64 -> octmnist_64.npz, 128 -> octmnist_128.npz, ..."""
    return os.path.join(root, "octmnist.npz" if size == 28 else f"octmnist_{size}.npz")


def squeeze_label(y) -> int:
    """medmnist gives each label as an array of shape (1,). Turning it into a plain int makes a
    batch of labels shape (B,), which CrossEntropyLoss accepts directly.
    (A named function, not a lambda, so DataLoader workers can pickle it on Windows.)"""
    return int(y[0])


def load_split(split: str, size: int = 28, root: str = DEFAULT_ROOT, transform=None,
               as_rgb: bool = False) -> OCTMNIST:
    """Loads one split ('train' / 'val' / 'test'); downloads the file first if it is missing.
    as_rgb=True copies the grey channel three times (needed by ImageNet-pretrained models)."""
    if size not in SIZES:
        raise ValueError(f"size must be one of {SIZES}, got {size}")
    os.makedirs(root, exist_ok=True)
    path = npz_path(size, root)
    try:
        return OCTMNIST(
            split=split,
            size=size,
            root=root,
            download=not os.path.exists(path),  # file already there -> no re-download / MD5 check
            transform=transform,
            target_transform=squeeze_label,
            as_rgb=as_rgb,
        )
    except (zipfile.BadZipFile, EOFError) as e:
        raise RuntimeError(f"{path} looks corrupted (interrupted download?). "
                           f"Delete it and run again.") from e


# --------------------------------------------------------------------------- transforms

def compute_mean_std(imgs: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Pixel mean and std of the TRAINING images on a 0-1 scale.
    2,000 random images are accurate enough; converting all of them to float would need
    several GB of RAM at 128/224."""
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(imgs), size=min(n, len(imgs)), replace=False))
    x = imgs[idx].astype(np.float32) / 255.0
    return float(x.mean()), float(x.std())


def build_augment() -> transforms.Compose:
    """Augmentations that still produce a realistic OCT scan (PIL image in, PIL image out)."""
    return transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),                       # like a left/right eye mirror -> realistic
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),  # small tilt and shift of the scan
        transforms.ColorJitter(brightness=0.2, contrast=0.2),         # brightness/contrast differences between devices
        # NO vertical flip: the top-to-bottom order of the retinal layers is anatomical.
        # An upside-down OCT never occurs, so it would teach the model an impossible image.
    ])


def build_transform(mean: list[float], std: list[float], train: bool, aug: bool = False,
                    resize_to: int | None = None) -> transforms.Compose:
    """Image -> normalised tensor. Augmentation is added ONLY when train=True and aug=True."""
    steps = []
    if resize_to is not None:
        # Optional extra experiment: upscale e.g. 28 -> 128 and compare with native 128.
        # Upscaling adds no new detail; any gain would come from larger feature maps.
        steps.append(transforms.Resize((resize_to, resize_to),
                                       interpolation=transforms.InterpolationMode.BILINEAR,
                                       antialias=True))
    if train and aug:
        steps.append(build_augment())
    steps += [transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)]
    return transforms.Compose(steps)


def make_eval_transform(norm: dict) -> transforms.Compose:
    """Rebuilds the val/test preprocessing from the 'norm' dict saved in every checkpoint
    (used by evaluate.py and demo.py, so new images get exactly the training preprocessing)."""
    return build_transform(norm["mean"], norm["std"], train=False, resize_to=norm.get("resize_to"))


# --------------------------------------------------------------------------- DataLoaders

def get_loaders(size: int = 28, batch_size: int = 128, aug: bool = False, pretrained: bool = False,
                root: str = DEFAULT_ROOT, resize_to: int | None = None, num_workers: int | None = None,
                seed: int = 0):
    """Returns train_dl, val_dl, test_dl, norm.

    size        : 28 / 64 / 128 / 224 (native MedMNIST+ resolutions)
    aug         : if True, augmentation is applied to TRAIN only (never to val/test)
    pretrained  : True for ImageNet models -> 3 channels + ImageNet mean/std;
                  False for scratch models -> 1 channel + train mean/std
    resize_to   : optional resize (extra experiment, e.g. size=28, resize_to=128)
    num_workers : None -> 0 on Windows (avoids multiprocessing issues), 2 elsewhere
    seed        : fixes the shuffling order of train -> runs are repeatable
    norm        : dict with the preprocessing used (saved in checkpoints, reused by the demo)
    """
    if num_workers is None:
        num_workers = 0 if os.name == "nt" else 2

    train_ds = load_split("train", size, root, as_rgb=pretrained)
    if pretrained:
        mean, std = list(IMAGENET_MEAN), list(IMAGENET_STD)
    else:
        m, s = compute_mean_std(train_ds.imgs)  # TRAIN only; the same values are applied to val/test
        mean, std = [m], [s]
    train_ds.transform = build_transform(mean, std, train=True, aug=aug, resize_to=resize_to)

    eval_tf = build_transform(mean, std, train=False, resize_to=resize_to)
    val_ds = load_split("val", size, root, transform=eval_tf, as_rgb=pretrained)
    test_ds = load_split("test", size, root, transform=eval_tf, as_rgb=pretrained)

    kw = dict(batch_size=batch_size, num_workers=num_workers,
              pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0)
    train_dl = DataLoader(train_ds, shuffle=True, drop_last=True,  # drop_last: a 1-image last batch breaks BatchNorm
                          generator=torch.Generator().manual_seed(seed), **kw)
    val_dl = DataLoader(val_ds, shuffle=False, **kw)
    test_dl = DataLoader(test_ds, shuffle=False, **kw)

    norm = {"size": size, "resize_to": resize_to, "as_rgb": bool(pretrained),
            "mean": [float(v) for v in mean], "std": [float(v) for v in std]}
    return train_dl, val_dl, test_dl, norm


def get_class_weights(labels) -> torch.Tensor:
    """'Balanced' weights: weight of class c = N / (K * number of images of class c)
    (same formula as sklearn's class_weight='balanced'). A mistake on a rare class
    (Drusen, DME) then costs more in the loss than a mistake on a common class (Normal).
    Call it with TRAIN labels only: get_class_weights(train_dl.dataset.labels)"""
    counts = np.bincount(np.asarray(labels).ravel(), minlength=NUM_CLASSES)
    return torch.tensor(counts.sum() / (NUM_CLASSES * counts), dtype=torch.float32)


# --------------------------------------------------------------------------- figures

def save_class_grid(ds: OCTMNIST, path: str, per_class: int = 8, seed: int = 0) -> str:
    """per_class RAW images of every class (no augmentation / normalisation) - for the report."""
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    labels = np.asarray(ds.labels).ravel()
    fig, axes = plt.subplots(NUM_CLASSES, per_class, figsize=(1.5 * per_class, 1.6 * NUM_CLASSES),
                             squeeze=False)
    for c, name in enumerate(CLASS_NAMES):
        for ax, i in zip(axes[c], rng.choice(np.flatnonzero(labels == c), per_class, replace=False)):
            ax.imshow(ds.imgs[i], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[c, 0].set_ylabel(name, fontsize=12)
    fig.suptitle(f"OCTMNIST {ds.split} examples - {ds.size}x{ds.size}")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def save_aug_preview(ds: OCTMNIST, path: str, n: int = 7, seed: int = 0) -> str:
    """One image per class: the original on the left, n augmented versions next to it.
    Check by eye: does every version still look like a real OCT scan?"""
    import matplotlib.pyplot as plt

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    aug = build_augment()
    labels = np.asarray(ds.labels).ravel()
    fig, axes = plt.subplots(NUM_CLASSES, n + 1, figsize=(1.5 * (n + 1), 1.6 * NUM_CLASSES), squeeze=False)
    for c, name in enumerate(CLASS_NAMES):
        img = Image.fromarray(ds.imgs[rng.choice(np.flatnonzero(labels == c))])
        for j, ax in enumerate(axes[c]):
            ax.imshow(img if j == 0 else aug(img), cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[c, 0].set_ylabel(name, fontsize=12)
    axes[0, 0].set_title("original", fontsize=10)
    fig.suptitle(f"Augmentation preview - {ds.size}x{ds.size}")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
