# Reproducing Change3D

The starting point is Change3D at commit `2f51deae1b23f444b4ed5e5262d8884769c0d46f`.

## Result

Trained on clean pairs with batch 16 for 80,000 steps, our run reaches an F1 of **91.65** on the LEVIR-CD test set; the Change3D paper reports 91.82. The result is stored in [experiments/official/gate_test.json](experiments/official/gate_test.json).

```bash
bash experiments/official/launch.sh original
python experiments/official/gate_test.py --run experiments/official/runs/original
```

## Changes to the Change3D code

- `model/trainer.py`: training stops with an error if the pretrained weights cannot be loaded.
- `scripts/train_BCD.py`: checkpoints are selected on the validation set instead of the test set.
- The network, loss, normalization and data augmentation are unchanged.

New files are `scripts/prepare_levir.py`, `scripts/verify_levir.py`, `scripts/reproduce_bcd.py` (a small single-GPU training script) and everything in `experiments/`. DualStem replaces the first convolution from outside, in `experiments/official/train_official.py`, so the files in `model/` stay as they are.

## Data

LEVIR-CD has 445 / 64 / 128 image pairs of 1024×1024 pixels for training, validation and testing. They are cropped without overlap into 7,120 / 1,024 / 2,048 tiles of 256×256 pixels. The archives come from a fixed version of a Hugging Face mirror and are checked by SHA-256.

```bash
python scripts/prepare_levir.py --archives /path/to/levir_zips --output /path/to/LEVIR-CD-256 --download
python scripts/verify_levir.py --archives /path/to/levir_zips --data /path/to/LEVIR-CD-256 --output data_check.json
```

A few label files contain gray values between 0 and 255. The tiles keep these values, and every value above 0 counts as change.
