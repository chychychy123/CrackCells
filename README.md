# CrackCells: Tracing Grid Bias in Thin Crack Segmentation

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1%2B-EE4C2C)](https://pytorch.org/) [![Task](https://img.shields.io/badge/task-thin%20crack%20segmentation-5042A6)](#main-results)

[Overview](#overview) · [Data](#data-preparation) · [Train](#train-crackcells) · [Evaluate](#evaluate-crackcells) · [Results](#main-results) · [Reproduction guide](REPRODUCE.md)

**Can a grid used only during training leave a visible pattern in segmentation errors?** CrackCells studies this question with two training signals and a distance-matched control. The deployed model is a ResNet-18 U-Net with 14.24M parameters.

## Overview

<p align="center">
  <img src="assets/framework.png" alt="CrackCells encoder and decoder with two training branches for cell occupancy and local pixel reweighting" width="100%">
</p>

A crack can cross a cell without touching its center. **Cell Occupancy Prediction (COP)** max-pools the annotation into 4 × 4 cells and trains a 65-parameter head on stride-four features. **Local Pixel Reweighting (LPR)** gives extra weight to every pixel in an occupied cell. It keeps the background labels inside that cell, so the model must still trace the crack. COP is removed at inference.

Two background pixels one pixel from a crack can receive different penalties. **Distance** keeps the total weight in each Chebyshev distance band and shares it equally among the pixels in that band. Moving only the LPR grid while holding the decoder and COP fixed lets us trace the source of the asymmetry.

[Vector diagram](assets/framework_full.pdf) · [Editable SVG](assets/framework.svg) · [Network](model.py) · [Training objectives](objectives.py)

## Requirements

Use Python 3.11 or 3.12 and a [PyTorch build](https://pytorch.org/get-started/locally/) compatible with your GPU. Run commands from the repository root. The example below targets the CUDA 12.1 build used for the main experiments.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python check.py
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. The training default is a single visible GPU with BF16 support. Use `--device cpu` for local checks or `--fp32` on a GPU without BF16. Changing precision can change scores.

## Data Preparation

Download the three author releases linked below. The extraction code is `1234`. Keep the original file names and remove any redundant top-level directory created by your archive utility.

| Dataset | Archive | Fit | Val | Test | Split and file hashes |
|:--|:--|--:|--:|--:|:--|
| DeepCrack | [DeepCrack.zip](https://pan.baidu.com/s/1rDXXX6GqQ61d9IBbZXCXjw?pwd=1234) | 240 | 60 | 237 | [CSV](splits/DeepCrack.csv) |
| CrackForest (CFD) | [carckforest.rar](https://pan.baidu.com/s/1C1hxXyzcGe8H3ywWO8CwJQ?pwd=1234) | 75 | 19 | 24 | [CSV](splits/CrackForest.csv) |
| CrackTree260 | [cracktree260.rar](https://pan.baidu.com/s/1L5vHABXthvY02Sb9sC32yw?pwd=1234) | 168 | 42 | 50 | [CSV](splits/CrackTree260.csv) |

```text
data/
├── DeepCrack/
│   ├── train_img/
│   ├── train_lab/
│   ├── test_img/
│   └── test_lab/
├── carckforest/
│   ├── train/
│   │   ├── img/
│   │   └── lab/
│   └── test/
│       ├── img/
│       └── lab/
└── cracktree260/
    ├── train-img/
    ├── train-lab/
    ├── test-img/
    └── test-lab/
```

```bash
python prepare.py --data data --cache cache
```

For a single dataset, append `--dataset CrackForest`. The spelling `carckforest` follows the archive. Each manifest fixes the order, split and mask path. Leave the ten cross-folder Tree masks where they are. Images are converted to grayscale and resized bilinearly to 224 × 224. Masks use nearest-neighbor resizing followed by a threshold of 127.

## Train CrackCells

```bash
python train.py --dataset CrackForest --method crackcells --seed 1234 --out runs/cfd
```

The default run starts from scratch, takes 720 AdamW updates at batch size 16, and checks validation F1 every 30 updates. It retains the earliest checkpoint with maximal validation F1. Each run needs a new output directory. It writes `model.pt`, `config.json`, `order.npz`, `history.jsonl` and `completed.json`.

| Method flag | COP | LPR | Pixel readout |
|:--|:--:|:--:|:--|
| `base` | — | — | Direct |
| `cop` | ✓ | — | Direct |
| `lpr` | — | ✓ | Direct |
| `crackcells` | ✓ | ✓ | Direct |
| `distance` | ✓ | Within-band average | Direct |
| `random` | ✓ | Random grid origin per sample | Direct |
| `product` | ✓ | ✓ | Pixel × occupancy |

## Evaluate CrackCells

```bash
python evaluate.py --checkpoint runs/cfd/model.pt --split val --out runs/cfd/val
python evaluate.py --checkpoint runs/cfd/model.pt --split test --out runs/cfd/test
python predict.py --checkpoint runs/cfd/model.pt --image data/carckforest/test/img/001.jpg --out predictions/001
```

Evaluation saves probabilities, PNG masks, per-image counts and aggregate scores. Single-image inference defaults to CPU and returns a 224 × 224 binary mask and foreground probabilities. No pretrained checkpoints or datasets are bundled.

## Main Results

Test scores in percent, averaged over six paired seeds (1234–1239). Each model uses its validation-selected checkpoint. Gains are percentage points over the same pixel-only Base.

| Dataset | Base F1 | CrackCells F1 | Δ F1 | CrackCells IoU | Pixel AP |
|:--|--:|--:|--:|--:|--:|
| DeepCrack | 81.63 | **82.82** | +1.19 | 71.97 | 91.65 |
| CrackForest | 67.63 | **68.92** | +1.29 | 53.46 | 71.85 |
| CrackTree260 | 34.70 | **41.01** | +6.30 | 26.08 | 33.08 |

### Component ablation

| Test F1 (%) | DeepCrack | CrackForest | CrackTree260 |
|:--|--:|--:|--:|
| Base | 81.63 | 67.63 | 34.70 |
| Base + COP | 81.60 | 68.64 | 37.71 |
| Base + LPR | 82.26 | 67.60 | 38.17 |
| **CrackCells** | **82.82** | **68.92** | **41.01** |

[Per-seed results](paper/evidence/selected_runs.csv) · [Per-image scores](paper/evidence/selected_images.csv) · [Precision–recall curves](assets/precision_recall.pdf)

The initial choice between CrackCells and Product used image-weighted test F1 for seeds 1234–1236. The later seeds reuse the same images. These figures describe an exploratory comparison. The fixed-step grid experiments use separate seeds and a different checkpoint rule.

### Grid sensitivity

<p align="center">
  <img src="assets/examples.png" alt="Input, ground truth, two segmentations and prediction flips after a one-pixel shift" width="760">
</p>

Examples from the fixed-step study at seed 1240. White pixels in the last two columns mark decisions that flip after a one-pixel right shift and realignment. C, R and D denote CrackCells, Random and Distance. These cases were selected by the median reduction in score movement at occupancy switches.

## Reproduce the paper

```bash
# Audit the archived results without a GPU or dataset.
python paper/evidence/verify_tables.py
python paper/evidence/verify_paired.py

# Preview the commands for one paired ablation, then execute them.
python reproduce.py main --dataset CrackForest --seed 1234
python reproduce.py main --dataset CrackForest --seed 1234 --run
```

See [REPRODUCE.md](REPRODUCE.md) for all seeds, the fixed-budget runs, grid recovery, one-pixel translations and numerical checks. [Research scripts](reference/README.md) document the supplementary analyses.

## Acknowledgments

We thank the authors of DeepCrack, CrackForest, CrackTree260 and [DCDRNet](https://github.com/huangrihua987/DCDRNet) for their released resources. The paired Base is our ResNet-18 U-Net reconstruction. All four component comparisons share the same inference architecture.
