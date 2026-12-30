# DualStem: Change3D under One-Sided Image Degradation

Final project of CS460 Computer Vision, Macau University of Science and Technology.

Change detection compares two images of the same place taken at different times. This project asks what happens to [Change3D](https://github.com/zhuduowang/Change3D) (CVPR 2025) on the building change dataset LEVIR-CD when only one of the two images is degraded, and adds DualStem, a small change to the input layer that makes the model more robust to brightness and contrast changes.

- A degraded new image hurts much more than a degraded old image. Under downsampling and blur, the first mainly causes missed detections and the second mainly causes false alarms.
- Randomly degrading one image during training (`diverse`) fixes most of the loss from downsampling, blur, noise and JPEG, but makes the model weaker under most brightness, contrast and fog changes.
- DualStem raises the mean F1 over 30 ImageNet-C brightness, contrast and fog conditions from 59.86 to 72.41 on the test set. F1 on clean pairs drops by 0.14 (0.39 on the validation set).

## Method

DualStem replaces the first convolution of the encoder. Each image enters twice: the raw image, and a copy standardized per channel to a fixed mean and standard deviation.

- The new weights start at zero, so training starts from the original Change3D.
- The standard deviation has a lower bound, so that noise and compression artifacts in low-contrast tiles are not amplified.
- During training, the raw image is hidden for half of the samples, so that the model learns to use the copy.

The training data, loss and number of steps are the same as for `diverse`. The change adds 648 parameters and needs no information about which image is degraded. The code is the class `DualPathStem` in [experiments/official/train_official.py](experiments/official/train_official.py); the training arm is called `dual`.

## Results

F1 (%) on the LEVIR-CD test set, trained for 80,000 steps. The test set was used once for this comparison, after all models were final.

| Model | Clean pairs | Seen types (16) | ImageNet-C (30) |
|---|---|---|---|
| `original`: Change3D trained on clean pairs (1 seed) | 91.65 | 45.09 | 66.15 |
| `diverse`: one image of a pair randomly degraded in training (3 seeds) | **91.68** | **89.60** | 59.86 |
| `dual`: DualStem (3 seeds) | 91.53 | 89.44 | **72.41** |

"Seen types" are downsampling, blur, noise and JPEG on one image. "ImageNet-C" is brightness, contrast and fog at five severities on the old or the new image; no model saw these in training.

DualStem still fails under strong contrast loss: on the validation set, its mean F1 is 15.6 at ImageNet-C contrast severities 3 to 5 on the new image.

## Requirements

- One CUDA GPU. We used Python 3.11.9, PyTorch 2.2.0 with CUDA 11.8 and torchvision 0.17.0. Training ran on a rented RTX 4090 (24 GB, Linux).
- The Python packages in [requirements.txt](requirements.txt).

```bash
git clone https://github.com/Karnes-ss/Change3D-DualStem.git && cd Change3D-DualStem
conda create -n change3d python=3.11 -y && conda activate change3d
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Pretrained models

**Backbone.** Change3D is built on the Kinetics-400 X3D-L weights of PyTorchVideo (SHA-256 `19c99d8ab8f2aceab4f8a59a85f6dbc3c7f3a262a798ca95b906709ed100866b`):

```bash
mkdir -p weights
wget -O weights/X3D_L.pyth https://dl.fbaipublicfiles.com/pytorchvideo/model_zoo/kinetics/X3D_L.pyth
```

**Trained models.** The seven models of the results table are in [release v1.0](https://github.com/Karnes-ss/Change3D-DualStem/releases/tag/v1.0) (185 MB, checksums in `SHA256SUMS`):

```bash
wget https://github.com/Karnes-ss/Change3D-DualStem/releases/download/v1.0/change3d_crossres_runs.zip
mkdir -p experiments/official/runs && unzip change3d_crossres_runs.zip -d experiments/official/runs
```

| Folder | Model | Seed |
|---|---|---|
| `original` | Change3D trained on clean pairs | 20261126 |
| `diverse`, `diverse_s20261127`, `diverse_s20261128` | Change3D with one-sided degradation training | 20261126, 20261127, 20261128 |
| `dual`, `dual_s20261127`, `dual_s20261128` | DualStem | 20261126, 20261127, 20261128 |

## Preparation for testing

Run all commands from the repository root.

**1. Data.** This downloads LEVIR-CD (checked by SHA-256) and crops it into 256×256 tiles. Testing needs only the test split (2,048 tiles). Set `HF_ENDPOINT=https://hf-mirror.com` if Hugging Face is slow.

```bash
export FILE_ROOT=/path/to/LEVIR-CD-256
python scripts/prepare_levir.py --archives /path/to/levir_zips --output $FILE_ROOT --download --splits test
```

**2. Test.**

```bash
export PRETRAINED=weights/X3D_L.pyth
export RUNS=experiments/official/runs
SEL="original diverse diverse_s20261127 diverse_s20261128 dual dual_s20261127 dual_s20261128"
for V in main extra imagenetc; do
  python experiments/official/evaluate.py --runs $RUNS --select $SEL --step 80000 --split test --views $V \
    --file-root $FILE_ROOT --pretrained $PRETRAINED --out $RUNS/eval_test_$V.json
done
python experiments/official/dual_groups.py --runs $RUNS --split test --out $RUNS/eval_test_dual_groups.json
```

`main` holds clean pairs and 24 degradations, `extra` three further brightness changes, and `imagenetc` the 30 ImageNet-C conditions. Each output file holds F1, precision and recall of every model and the differences between models of the same seed with 95% intervals. The group means in `eval_test_dual_groups.json` should match the results table. For a quick check, add `--limit 32` to `evaluate.py` to use only the first 32 tiles.

## Training

```bash
python scripts/prepare_levir.py --archives /path/to/levir_zips --output $FILE_ROOT --download
bash experiments/official/launch.sh original diverse dual
SEED=20261127 bash experiments/official/launch.sh diverse dual
SEED=20261128 bash experiments/official/launch.sh diverse dual
```

The settings, the ablation models and the list of result files are in [experiments/official/README.md](experiments/official/README.md).

## Repository layout

| Path | Content |
|---|---|
| `experiments/official/` | DualStem, training, evaluation and analysis scripts, and the result files behind the report |
| `experiments/long_run/` | Degradation functions and evaluation code used by `experiments/official/`, and the scripts of the pilot study |
| `scripts/prepare_levir.py`, `scripts/verify_levir.py` | Download, crop and check LEVIR-CD |
| `model/`, `data/`, `utils/`, `eval_func/`, other files in `scripts/` | Change3D code; our changes to it are listed in [REPRODUCTION.md](REPRODUCTION.md) |
| [PLAN.md](PLAN.md) | Experiment plan and evaluation rules with the date of every change (in Chinese) |
| [docs/references.bib](docs/references.bib) | References of the report |

## Acknowledgement and license

This repository is based on [Change3D](https://github.com/zhuduowang/Change3D) at commit `2f51dea`; its original README is kept as [README_Change3D.md](README_Change3D.md). Change3D is released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), and our changes use the same license.
