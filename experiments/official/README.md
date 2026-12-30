# Experiments of the report

All models use the training settings of Change3D: batch 16, 80,000 steps, Adam, learning rate 2e-4 with poly decay and a 200-step warm-up. Two things differ from `scripts/train_BCD.py`:

- **Paired runs.** Every random choice of a training sample depends only on the seed and the sample index. Models with the same seed therefore see the same tiles, the same augmentation and the same degraded images.
- **Reported model.** We always report the model at the last step, not the best step on the validation set.

The experiment plan and the evaluation rules are in [PLAN.md](../../PLAN.md) (in Chinese).

## Training

```bash
bash experiments/official/setup_autodl.sh      # optional: environment, backbone and data on an AutoDL instance
export FILE_ROOT=/path/to/LEVIR-CD-256
export PRETRAINED=weights/X3D_L.pyth
export RUNS=experiments/official/runs
```

Full training, 80,000 steps:

```bash
bash experiments/official/launch.sh original diverse dual
SEED=20261127 bash experiments/official/launch.sh diverse dual
SEED=20261128 bash experiments/official/launch.sh diverse dual
```

Continued training for the ablation study, 10,000 steps from the `diverse` model of the same seed:

```bash
INIT=$RUNS/diverse/step_80000.pth bash experiments/official/launch.sh diverse_ft rs_ft dual_ft
INIT=$RUNS/diverse_s20261127/step_80000.pth SEED=20261127 bash experiments/official/launch.sh diverse_ft rs_ft dual_ft
INIT=$RUNS/diverse_s20261128/step_80000.pth SEED=20261128 bash experiments/official/launch.sh diverse_ft rs_ft dual_ft
```

`launch.sh` skips finished runs and resumes interrupted ones.

| Arm | Name in the report |
|---|---|
| `original`, `diverse`, `dual` | *original*, *diverse*, DualStem |
| `diverse_ft`, `rs_ft`, `dual_ft` | *diverse* (continued), Standardized images only, DualStem (continued) |
| `recall_ft` | Heavier penalty on misses |
| `dir_ft` | Penalty by direction |
| `rs_dir_ft` | Standardization + penalty by direction |
| `diverse_new` | Degrading the new image more often |
| `distill` | Feature correlation distillation; needs `TEACHER=$RUNS/original/step_80000.pth` |
| `full_ft` | Wider training degradation |
| `mixed`, `wide`, `new_distill`, `hicd_ft`, `hicd_ft_distill`, `photo_ft` | Not used in the report; `new_distill` and `photo_ft` were stopped before they finished |

## Evaluation

The commands for the test set are in the [main README](../../README.md#preparation-for-testing). Without `--split test`, the same script uses the validation set:

```bash
python experiments/official/evaluate.py --runs $RUNS --select diverse dual --views imagenetc \
  --file-root $FILE_ROOT --pretrained $PRETRAINED --out $RUNS/eval_val_imagenetc.json
```

Models from continued training need `--step 10000`. `--test-time-std` standardizes both images at test time without changing the model.

| Script | Purpose |
|---|---|
| `train_official.py`, `launch.sh` | Training; DualStem is the class `DualPathStem` |
| `evaluate.py`, `imagenetc_corruptions.py` | F1, precision and recall under all test conditions |
| `combine_counts.py`, `dual_groups.py` | Statistics and group means from the counts that `evaluate.py` saved |
| `gate_test.py` | Test F1 of the reproduced Change3D on clean pairs |
| `check_radiometric.py`, `brightness_cue.py`, `order_haze_check.py`, `contrast_quartile_dual.py` | Analysis of brightness differences and standardization |
| `stem_paths.py` | How much DualStem uses the raw image and the copy |
| `feature_drift.py`, `probe_side.py`, `merge_weights.py` | Further analysis, not used in the report |

## Result files

| Report | Files |
|---|---|
| Tables V, VI, VIII, IX, Fig. 3 (test set) | `evaluation_test_main.json`, `evaluation_test_extra.json`, `evaluation_test_imagenetc.json`; group means in `evaluation_test_dual_groups.json` |
| Table VII | `order_haze_check_val.json`, `evaluation_val_dual_scratch3.json`, `evaluation_val_tts.json` |
| Table X, full training | `evaluation_val_dual_groups.json`, `evaluation_val_tts.json`, `evaluation_val_imagenetc_tts.json` |
| Table X, continued training | `evaluation_val_four_cell.json`, `evaluation_val_dual.json`, `evaluation_val_imagenetc_rs.json` |
| Table XI | `evaluation_val_four_cell.json`, `evaluation_val_full_method.json`, `evaluation_val_interim.json`, `evaluation_val_B_s1.json` |
| Analysis in the text | `brightness_cue_val.json`, `contrast_quartile_dual_val.json`, `stem_paths_val.json` |

The remaining `evaluation_val_*.json` files hold single-seed or additional results on the validation set.
