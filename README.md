# CS4011 Term Project: Retinal OCT Image Classification with Residual CNNs

Four-class classification of retinal OCT images from OCTMNIST: choroidal neovascularization (CNV),
diabetic macular edema (DME), Drusen and Normal.

## Installation and inference (demo)

Requirements: Python 3.9 or later. From the project directory:

```sh
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python demo.py
```

`python demo.py` loads the saved demo model (chosen from the four primary models by validation macro-F1, see `results/summary.json`)
and prints the predicted class and the four softmax scores for a held-out test image. Other images and models:

```sh
python demo.py results/oct_test_0000.png --checkpoint runs/resnet18/best.pt
python demo.py /path/to/image.png --checkpoint runs/residual/best.pt
```

For a click-through version, run `python demo_gui.py` (uses tkinter, which ships with Python; sample test scans are in `results/samples/`).

Inference runs offline on the CPU (`--device cpu|mps|cuda` is optional). `Demo.ipynb` uses the same
function and also shows the image (open it after `python -m pip install notebook`). The models are for coursework only, not for clinical use.

## Reproducing the experiments

A CUDA GPU is recommended; the delivered results were trained on an NVIDIA GeForce RTX 3060 Laptop GPU (see each `run.json` for exact software, hardware and runtime). In Bash, one command runs everything:

```sh
bash run_experiments.sh
```

which is the same as:

```sh
python download_data.py            # official OCTMNIST files, MD5-verified
python -m unittest -v test_oct.py  # model, stage and metric checks
python explore.py                  # class distribution, examples, preprocessing check
for run in baseline resnet18 mobilenet_v2 efficientnet_b0 plain_deep residual resnet_weight resnet_augment resnet_28; do
  python oct.py "$run"
done
python evaluate.py --device cpu    # the only step that scores models on test
```

### Experimental design

| Run | Model | Input | Question |
|---|---|---|---|
| `baseline` | plain CNN, 4 conv, from scratch | 64 x 64 | reference result |
| `resnet18`, `mobilenet_v2`, `efficientnet_b0` | ImageNet-1K pretrained, frozen then fine-tuned | 64 x 64 | three pretrained CNNs vs the baseline |
| `plain_deep` vs `residual` | the same 12-conv CNN without / with identity shortcuts, from scratch | 64 x 64 | do residual shortcuts help? |
| `resnet_weight` | ResNet-18 + class-weighted loss | 64 x 64 | one change vs `resnet18` |
| `resnet_augment` | ResNet-18 + training augmentation | 64 x 64 | one change vs `resnet18` |
| `resnet_28` | ResNet-18 | 28 x 28 | input resolution, one change vs `resnet18` |

* **Data:** official OCTMNIST splits. All 97,477 training images, all 10,832 validation images for checkpoint
  selection, and 1,000 test images scored by `evaluate.py` after all runs finish. Exploratory split counts do not select models.
* **Preprocessing:** scratch CNNs read 1 channel standardized with the training-set mean and std. Pretrained
  CNNs read the gray image copied to 3 channels with ImageNet mean and std. Augmentation (horizontal flip and
  a small brightness change) is used only for training in `resnet_augment`.
* **Training:** AdamW, batch 128, weight decay 1e-4, cross-entropy, seed 42. Scratch CNNs: 15 epochs at lr 1e-3.
  Pretrained CNNs: 3 epochs with a frozen backbone (only the new 4-class head learns, lr 1e-3), then 12 epochs
  of fine-tuning the head and the last two backbone stages (ResNet-18 `layer3`-`layer4`, MobileNetV2
  `features[14:]`, EfficientNet-B0 `features[6:]`) at lr 1e-4. Both families get 15 epochs in total.
* **BatchNorm:** frozen layers keep the ImageNet running statistics (eval mode); BatchNorm layers inside the
  unfrozen stages update their statistics during fine-tuning.
* **Checkpoint selection:** the epoch with the highest validation macro-F1 is saved as `runs/<run>/best.pt`.

Exact settings, trainable layers, weight URLs and timings are stored in `runs/<run>/run.json`.

## Project files

| File | Purpose |
|---|---|
| `oct.py` | models, data loading, preprocessing, training of one run |
| `explore.py` | dataset exploration figures |
| `evaluate.py` | final test evaluation, comparison table, figures, data audit |
| `demo.py`, `Demo.ipynb` | inference with a saved model |
| `demo_gui.py` | desktop demo window: click a sample test scan, choose a model, see the prediction and the four scores (`python demo_gui.py`) |
| `download_data.py` | download and verify the official data |
| `test_oct.py` | unit tests |
| `run_experiments.sh` | the full pipeline |
| `runs/` | checkpoints, histories, configurations and selected indices |
| `results/` | metrics, learning curves, confusion matrices, predictions, exploration figures |
| `checkpoints.sha256` | checkpoint digests (`sha256sum -c checkpoints.sha256`; macOS: `shasum -a 256 -c checkpoints.sha256`) |
| `OCT-Technical-Report.docx` | technical report, including the individual contribution table (Section 11) |
| `OCT-Presentation.pptx` | presentation slides |

## Evidence and limitations

The official test split is not used for fitting or checkpoint selection. An earlier version of this project
(28 x 28 inputs, shorter training) was also scored on that same split, so these results are not an independent
external replication. Compare configurations descriptively: one initialization seed was used. An exact hash check is not a patient-level
or near-duplicate audit. The offline demo is for coursework only.

## Attribution

OCTMNIST is distributed through [MedMNIST](https://medmnist.com/) and [Zenodo 10519652](https://zenodo.org/records/10519652),
CC BY 4.0. Dataset reference: Yang et al., Scientific Data, 2023, doi:10.1038/s41597-022-01721-8.
Original OCT images: Kermany et al., Cell, 2018, doi:10.1016/j.cell.2018.02.010. Model implementations and
ImageNet-1K weights: [Torchvision](https://docs.pytorch.org/vision/stable/models.html); exact weight URLs are
recorded in the run metadata. AI assistance was used in preparing the implementation and documentation.

