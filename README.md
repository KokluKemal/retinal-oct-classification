# Retinal OCT Image Classification with Residual CNNs

CS4011 Deep Learning - term project 08.

**Task:** single-label classification of grey-scale retinal OCT scans into 4 classes -
CNV (choroidal neovascularization), DME (diabetic macular edema), Drusen, Normal.
**Data:** OCTMNIST (MedMNIST v2 / MedMNIST+), official splits: train 97,477 / val 10,832 / test 1,000.
Train and validation are imbalanced (Normal is the largest class, Drusen the smallest); the test split is balanced.
**Main metrics:** macro-F1 and per-class recall (+ accuracy, per-class precision, confusion matrix).

## Models

| Model | Type | Init | Course topic |
|---|---|---|---|
| `plain` | conventional VGG-style CNN, 13 conv layers, no shortcuts (baseline) | scratch | week 4 (VGG) |
| `residual` | the same network with identity shortcuts (ResNet basic blocks) | scratch | week 5 (ResNet) |
| `vgg16` | plain deep CNN | ImageNet-1K | weeks 4 + 6 |
| `resnet50` | residual shortcuts, x + F(x) | ImageNet-1K | weeks 5 + 6 |
| `densenet121` | dense shortcuts, concatenation [x, F(x)] | ImageNet-1K | weeks 5 + 6 |

`plain` and `residual` are identical layer by layer; the only difference is the skip connection.
All pretrained models get the same new head (global average pooling -> dropout -> linear, 4 outputs)
and are trained in two stages: **frozen** backbone (head only), then **fine-tuning** of the last block
(VGG16 conv block 5 / ResNet-50 layer4 / DenseNet-121 denseblock4) with a 10x smaller learning rate.
Frozen BatchNorm layers are kept in eval mode, so their ImageNet statistics do not change.

Other course topics used: optimisation (Adam, learning-rate reduction on plateau, early stopping),
regularisation (data augmentation, dropout, weight decay, class-weighted loss), first-layer feature-map
visualisation (`demo.py --feature-maps`).

## Setup

```bash
pip install -r requirements.txt
```

OCTMNIST is downloaded automatically (Zenodo, via the `medmnist` package) into `~/.medmnist`, outside the
repository. Preprocessing: scratch models use 1 channel normalised with the training-set mean/std; pretrained
models get the grey image copied to 3 channels and ImageNet normalisation. Statistics come from the training
split only; augmentation (horizontal flip, small rotation/shift, brightness/contrast) is applied to the
training split only. No vertical flip: the top-to-bottom order of retinal layers is anatomical.

## Step 1 - data exploration

```bash
python explore_data.py --size 28
python explore_data.py --size 128
```
Writes `figures/data/`: report, class distribution per split, examples per class, augmentation preview,
label checks and an exact-duplicate check between splits.

## Step 2 - experiments

One command = one run = one folder `runs/<name>/` (config, per-epoch history, best checkpoint,
curves, summary). `runs/results.csv` collects every run. Checkpoints are selected with **validation
macro-F1**; the test split is not used during development. Change one factor at a time.

| Run | Command | Question |
|---|---|---|
| E1 | `python train.py --name E1 --model plain --size 28` | baseline |
| E2 | `python train.py --name E2 --model residual --size 28` | do skip connections help? (E1 vs E2) |
| E3 | `python train.py --name E3 --model residual --size 28 --class-weight` | class weighting (E2 vs E3) |
| E4 | `python train.py --name E4 --model residual --size 28 --aug [--class-weight]` | augmentation |
| E5 | `python train.py --name E5 --model residual --size 64 [best flags]` | input resolution |
| E6 | `python train.py --name E6 --model residual --size 128 [best flags]` | input resolution (E4/E5/E6) |
| T1a | `python train.py --name T1a --model vgg16 --size 128 --stage frozen [best flags]` | VGG16, frozen |
| T1b | `python train.py --name T1b --model vgg16 --size 128 --stage finetune [best flags] --init-from runs/T1a/best.pt` | VGG16, fine-tuned |
| T2a/b | same with `--model resnet50` | ResNet-50 |
| T3a/b | same with `--model densenet121` | DenseNet-121 |
| D1/D2 (optional) | `--model plain --blocks 6` / `--model residual --blocks 6` (37 conv layers) | degradation problem of deep plain nets |

`[best flags]` = the `--class-weight` / `--aug` choice that gave the higher validation macro-F1 in E3/E4.
Pretrained models use 128x128: the same input as the largest scratch run (fair comparison) and about
3x cheaper than 224; global average pooling lets the ImageNet models accept this size unchanged. Defaults: Adam, batch 128, lr 1e-3 (fine-tuning 1e-4), max 30 / 5 / 10 epochs
(scratch / frozen / fine-tune), early stopping after 5 epochs without improvement, seed 0.
Useful options: `--workers 4`, `--batch-size 64` (if GPU memory runs out), `--who <name>`, `--dropout 0.3`.

Figures for the report (validation results):
```bash
python plot_compare.py --runs E1 E2 --labels "Plain CNN" "Residual CNN" --out figures/plain_vs_residual.png
python plot_compare.py --runs E2 E3 --bars --labels "no class weight" "class weight" --out figures/class_weighting.png
python plot_compare.py --runs E4 E5 E6 --bars --labels "28 px" "64 px" "128 px" --out figures/resolution.png
```

## Step 3 - final evaluation, error analysis, demo

Validation comparison at any time: `python evaluate.py --runs E1 E2 E3`.
**Once, after all choices are fixed** (per pretrained model, the better of stage a/b on validation):
```bash
python evaluate.py --split test --runs E1 E2 E6 T1b T2b T3b
```
Writes `results/test/`: `comparison.csv` (strategy, weights, settings, parameters, checkpoint MB,
inference time on the same hardware, accuracy, macro-F1, per-class precision/recall), a confusion matrix,
a figure with the most confident correct and wrong predictions per class, and a text report per model.

Demo (CPU, offline). Export unseen test images once, commit `samples/`, then run on any laptop:
```bash
python demo.py --ckpt runs/T2b/best.pt --export-samples samples --per-class 2 --wrong 2
python demo.py --ckpt runs/T2b/best.pt --images samples/*.png --feature-maps
```

## Running on Kaggle

Notebook settings: Internet **on**, Accelerator **GPU T4** (not needed for step 1).
```
!git clone https://github.com/<user>/<repo>.git
%cd <repo>
!pip install -q medmnist
!python train.py --name E1 --model plain --size 28 --workers 4 --who <name>
!zip -r runs_backup.zip runs        # download before the session ends
```
Teammates train on their own accounts; copy their `runs/<name>/` folders into `runs/` and run
`python collect_results.py` to rebuild the combined `runs/results.csv`.
Checkpoints (`*.pt`) are not committed (size); share them via a Drive link or a GitHub release.

## Files

| File | Purpose |
|---|---|
| `data.py` | download, official splits, normalisation, train-only augmentation, class weights |
| `explore_data.py` | step 1: dataset statistics and figures |
| `models.py` | plain / residual scratch CNNs, pretrained VGG16 / ResNet-50 / DenseNet-121, freezing |
| `train.py` | step 2: one training run |
| `metrics.py` | prediction, accuracy, macro-F1, per-class precision/recall, confusion matrix |
| `collect_results.py` | rebuilds `runs/results.csv` from the run folders |
| `plot_compare.py` | curves / per-class recall bars for 2-3 runs |
| `evaluate.py` | step 3: comparison table, confusion matrices, correct/wrong examples, timing |
| `demo.py` | live demo, sample export, first-layer feature maps |
| `plotstyle.py` | shared figure style |

## Sources

- Dataset: J. Yang et al., *MedMNIST v2*, Scientific Data, 2023 (CC BY 4.0); original images:
  D. Kermany et al., *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, Cell 172(5), 2018.
- Pretrained weights: torchvision ImageNet-1K (`VGG16_Weights.IMAGENET1K_V1`, `ResNet50_Weights.IMAGENET1K_V2`,
  `DenseNet121_Weights.IMAGENET1K_V1`). ImageNet contains natural photographs, no OCT scans.
- Architectures: Simonyan & Zisserman 2015 (VGG), He et al. 2016 (ResNet), Huang et al. 2017 (DenseNet).
