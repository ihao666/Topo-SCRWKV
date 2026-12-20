# Topo-SCRWKV

**Topology-Aware Supervision and Uncertainty-Guided Local Refinement for Efficient Crack Segmentation**

This repository contains the TAS loss, the two-channel SARR correction head,
the four dataset configurations and a compact command-line interface for training
and evaluating the model. The SCRWKV backbone is prepared separately.
The release contains no datasets or trained weights.

## Method

1. Train SCRWKV with BCE, Dice and topology-aware supervision (TAS).
   The four structural terms cover soft skeletons, local connectivity, endpoints
   and junctions. The TAS weight ramps up during training.
2. Freeze the backbone and decoder. Rank non-overlapping 8 × 8 tiles using
   0.6 times maximum uncertainty plus 0.4 times mean uncertainty. The SARR
   head processes a 14 × 14 window around each selected tile. Its two channels
   score foreground additions and removals. Only the central 8 × 8 pixels
   can change.
3. Apply the gates below on the 512 × 512 prediction grid. At most 2,048
   positions (0.78125%) are eligible for edits. The head has 24,618 parameters.

| Dataset | Stage 1 checkpoint epoch | Tiles | Add | Remove | Logit magnitude |
| --- | ---: | ---: | ---: | ---: | ---: |
| TUT | 28 | 32 | disabled | 0.65 | 0.25 |
| CrackMap | 50 | 32 | 0.45 | 0.65 | 0.25 |
| Crack500 | 15 | 32 | 0.55 | 0.75 | 0.25 |
| DeepCrack | 28 | 32 | 0.60 | 0.80 | 0.25 |

## Installation

Use Python 3.10, Git, an NVIDIA GPU, a matching CUDA toolkit with nvcc
and a C++ compiler. The reference environment uses PyTorch 2.7.0 with
CUDA 12.8 and torchvision 0.22.0. On Windows, install the Visual Studio 2022
C++ build tools. Run from the repository root inside a clean environment.

```bash
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
git clone https://github.com/zhxhzy/SCRWKV.git ../SCRWKV
python prepare_backbone.py ../SCRWKV
```

The preparation script reads commit `f3a1063f6043c769ef828c2ae95edf1029d76c40`
from the upstream clone and builds a local `_backbone/` directory.
It connects TAS to the decoder, exposes the dropout settings and applies
PyTorch/CUDA build compatibility changes. The upstream checkout stays unchanged.
The WKV extension compiles on the first model invocation.

## Data

Provide each dataset separately using its train, validation and test splits.
Use RGB photographs and matching binary masks stored as 0/255 PNGs.
Filenames must share a stem. For example, `train_img/001.jpg` pairs
with `train_lab/001.png`.

```text
data/TUT/
  train_img/    train_lab/
  val_img/      val_lab/
  test_img/     test_lab/
```

## Run

The following example uses TUT. Change the dataset key and the data folder
together for CrackMap, Crack500 or DeepCrack. Each output directory must be new.

```bash
python train_eval.py tas --dataset TUT --data data/TUT --output runs/tas
python train_eval.py sarr --dataset TUT --data data/TUT --weights runs/tas/tas.pth --output runs/sarr
python train_eval.py evaluate --dataset TUT --data data/TUT --weights runs/sarr/deployment_epoch2.pth --split val --output runs/val2
python train_eval.py evaluate --dataset TUT --data data/TUT --weights runs/sarr/deployment_epoch4.pth --split val --output runs/val4
```

The training entry point runs to the reported backbone checkpoint epoch
on a 50-epoch schedule. Stage 2 trains the head for four epochs.
Choose the checkpoint using validation data and keep the gates fixed.
The next commands illustrate usage if epoch 4 was selected.

```bash
python train_eval.py evaluate --dataset TUT --data data/TUT --weights runs/sarr/deployment_epoch4.pth --split test --output runs/test
python run_inference.py --dataset TUT --weights runs/sarr/deployment_epoch4.pth --image example.jpg --output runs/prediction
```

The deployment file contains two FP32 state dictionaries, `scrwkv` and
`sarr`. Single-image inference writes refined logits, a score PNG,
a PNG-threshold mask and a logit-sign mask. Quantization can produce
differences between the two binary masks.

## Evaluation

The score PNG is obtained by normalizing raw logits by the image maximum,
rounding and clipping to 8 bits. The evaluator reports nonpositive maxima.
Precision, recall and F1 pool pixel counts at PNG > 0. ODS maximizes the
mean per-image F1 over thresholds from 0.00 to 0.99 in increments of 0.01.
OIS averages the per-image maxima. mIoU maximizes the mean per-image
two-class IoU over the same grid. clDice pools Zhang–Suen skeleton counts
before computing the harmonic mean of topology precision and sensitivity.

The commands use fixed settings. They do not reconstruct the historical
hyperparameter search. Exact paper values depend on the original data
splits, trained weights and execution environment.

## Code map

| File | Purpose |
| --- | --- |
| `topology.py` | Soft skeletonization, relative crossing numbers and balanced TAS |
| `geometry.py` | Binary skeletons for SARR supervision and clDice |
| `sarr_error_head.py` | Candidate ranking, local encoding, head training and gated edits |
| `dataset_settings.json` | Dataset-specific parameters and inference gates |
| `training.py`, `optim.py`, `train_eval.py` | Model construction, optimization and command-line stages |
| `run_inference.py`, `metrics.py` | Deployment and evaluation |
| `prepare_backbone.py`, `wkv_build.py` | Upstream integration and build support |

## Acknowledgments

Topo-SCRWKV builds on [SCRWKV](https://github.com/zhxhzy/SCRWKV).
The differentiable skeletonization follows the morphological approach
of [clDice](https://github.com/jocpae/clDice). Please cite the original
works when using these components. Third-party code remains subject
to its original terms.
