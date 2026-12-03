"""
models.py - every model of the project
======================================

Scratch models (syllabus week 4 -> week 5):
  plain     VGG-style conventional CNN: stacked 3x3 convolutions + BatchNorm + ReLU, no shortcuts
  residual  the SAME network with identity shortcuts (ResNet basic blocks): out = ReLU(F(x) + x)
  Both are identical layer by layer (13 conv layers with the default 2 blocks per stage);
  the only difference is the skip connection, so a difference in results can be attributed to it.
  Global average pooling at the end -> the same model works for 28, 64 and 128 inputs.

Pretrained models (torchvision, ImageNet-1K weights; syllabus weeks 4, 5 and 6):
  vgg16        plain network, no shortcuts                     (week 4)
  resnet50     residual shortcuts: x + F(x)                    (week 5)
  densenet121  dense shortcuts: concatenation [x, F(x)]        (week 5)
  All three get the same new head: global average pooling -> dropout -> Linear(features -> 4).

Transfer-learning stages (workflow step 8):
  frozen    backbone frozen, only the new head is trained
  finetune  head + the LAST block(s) are trained with a smaller learning rate:
            vgg16 -> conv block 5 | resnet50 -> layer4 | densenet121 -> denseblock4 + norm5
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models as tvm

SCRATCH = ("plain", "residual")
PRETRAINED = ("vgg16", "resnet50", "densenet121")
MODEL_NAMES = SCRATCH + PRETRAINED

# For every pretrained model: weights used, name of the new head, blocks opened for fine-tuning
PRETRAINED_SPECS = {
    "vgg16": {
        "weights": "VGG16_Weights.IMAGENET1K_V1",
        "head": "classifier",
        "last_blocks": ["features.24", "features.26", "features.28"],  # conv5_1, conv5_2, conv5_3
    },
    "resnet50": {
        "weights": "ResNet50_Weights.IMAGENET1K_V2",
        "head": "fc",
        "last_blocks": ["layer4"],
    },
    "densenet121": {
        "weights": "DenseNet121_Weights.IMAGENET1K_V1",
        "head": "classifier",
        "last_blocks": ["features.denseblock4", "features.norm5"],
    },
}


# --------------------------------------------------------------------------- scratch models

class Block(nn.Module):
    """Two 3x3 convolutions. residual=True adds the block input back before the last ReLU."""

    def __init__(self, c_in: int, c_out: int, stride: int, residual: bool):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.relu = nn.ReLU(inplace=True)
        self.residual = residual
        self.shortcut = None
        if residual and (stride != 1 or c_in != c_out):
            # the shape changes (fewer pixels, more channels) -> a 1x1 conv reshapes the input
            self.shortcut = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False),
                                          nn.BatchNorm2d(c_out))

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.residual:
            out = out + (x if self.shortcut is None else self.shortcut(x))  # the skip connection
        return self.relu(out)


class SmallCNN(nn.Module):
    """stem -> 3 stages (32, 64, 128 channels; stages 2 and 3 halve the image size) -> GAP -> head"""

    def __init__(self, residual: bool, in_ch: int = 1, num_classes: int = 4,
                 widths=(32, 64, 128), blocks_per_stage: int = 2, dropout: float = 0.0):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_ch, widths[0], 3, padding=1, bias=False),
                                  nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))
        layers, c_in = [], widths[0]
        for i, c_out in enumerate(widths):
            for j in range(blocks_per_stage):
                stride = 2 if (i > 0 and j == 0) else 1
                layers.append(Block(c_in, c_out, stride, residual))
                c_in = c_out
        self.stages = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)  # global average pooling: any input size works
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, num_classes))
        for m in self.modules():  # same initialisation for both twins -> fair comparison
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        return self.head(self.pool(self.stages(self.stem(x))))


# --------------------------------------------------------------------------- pretrained models

def _new_head(in_features: int, num_classes: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))


def build_pretrained(name: str, num_classes: int = 4, dropout: float = 0.0,
                     imagenet_weights: bool = True) -> nn.Module:
    """imagenet_weights=False builds the same architecture with random weights; evaluate.py and
    demo.py use that, because the trained weights are loaded from our own checkpoint anyway."""
    if name == "vgg16":
        m = tvm.vgg16(weights=tvm.VGG16_Weights.IMAGENET1K_V1 if imagenet_weights else None)
        m.avgpool = nn.AdaptiveAvgPool2d(1)                # 512 x 1 x 1 instead of 512 x 7 x 7
        m.classifier = _new_head(512, num_classes, dropout)  # replaces the 3 original FC layers
    elif name == "resnet50":
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2 if imagenet_weights else None)
        m.fc = _new_head(m.fc.in_features, num_classes, dropout)                  # 2048 -> 4
    elif name == "densenet121":
        m = tvm.densenet121(weights=tvm.DenseNet121_Weights.IMAGENET1K_V1 if imagenet_weights else None)
        m.classifier = _new_head(m.classifier.in_features, num_classes, dropout)  # 1024 -> 4
    else:
        raise ValueError(f"unknown pretrained model {name!r}")
    return m


def build_model(name: str, num_classes: int = 4, dropout: float = 0.0, blocks: int = 2,
                imagenet_weights: bool = True) -> nn.Module:
    if name == "plain":
        return SmallCNN(residual=False, num_classes=num_classes, blocks_per_stage=blocks, dropout=dropout)
    if name == "residual":
        return SmallCNN(residual=True, num_classes=num_classes, blocks_per_stage=blocks, dropout=dropout)
    return build_pretrained(name, num_classes, dropout, imagenet_weights)


# --------------------------------------------------------------------------- freezing

def set_trainable(model: nn.Module, name: str, stage: str) -> str:
    """Decides which parameters are trained and returns a short description for the logs.
    scratch  -> everything | frozen -> new head only | finetune -> new head + last block(s)"""
    if stage == "scratch":
        for p in model.parameters():
            p.requires_grad = True
        return "all layers"
    spec = PRETRAINED_SPECS[name]
    prefixes = [spec["head"]] + (spec["last_blocks"] if stage == "finetune" else [])
    for pname, p in model.named_parameters():
        p.requires_grad = any(pname.startswith(pre + ".") for pre in prefixes)
    return "new head" if stage == "frozen" else "new head + " + ", ".join(spec["last_blocks"])


def freeze_bn_of_frozen_layers(model: nn.Module) -> None:
    """requires_grad=False stops the weights from changing, BUT a BatchNorm layer in train mode
    still updates its running mean/var with every batch. BatchNorm layers whose parameters are
    frozen are therefore switched to eval mode, so the frozen part really stays frozen.
    Must be called after every model.train()."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


def count_params(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":  # quick overview: python models.py
    for n in MODEL_NAMES:
        net = build_model(n, imagenet_weights=False)
        x = torch.zeros(2, 1 if n in SCRATCH else 3, 128, 128)
        print(f"{n:<12} params {count_params(net)[0] / 1e6:6.2f} M | output {tuple(net(x).shape)}")
