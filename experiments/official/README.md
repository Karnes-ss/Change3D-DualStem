# 正式实验：官方训练设置

设计依据见仓库根目录的 [PLAN.md](../../PLAN.md)，重点看 3.2、3.4、3.5 节。

本目录的训练使用 Change3D 官方设置：batch 16，80,000 步，Adam，lr 2e-4，poly 衰减，前 200 步 warmup，数据增强沿用官方代码。

与官方 `scripts/train_BCD.py` 相比，有两处不同：
- **配对设计**：训练时所有随机性都由（种子，样本序号）决定，与数据加载进程数无关。因此同一种子下，各组用到的图块、增强方式和被退化的日期完全相同。
- **报告用的模型**：一律取第 80,000 步的权重。验证集上表现最好的步数只记录下来，不用于挑选模型。

## 文件

| 文件 | 作用 |
|---|---|
| `train_official.py` | 训练，共 7 组：original、mixed、wide、diverse、diverse_new（方案 A）、distill（方案 B）、new_distill（A + B） |
| `launch.sh` | Linux 启动脚本：按顺序训练、自动续训，同一错误连续出现两次就停止 |
| `evaluate.py` | 在 PLAN.md 3.5 列出的全部条件下评估：14 种原有视图、6 种未见过的退化、SILI 设定、HiCD 设定；输出按种子配对的比较结果和判定结论 |
| `feature_drift.py` | B 的前提检验：同一模型在清晰输入和退化输入下，内部特征的相关性差距（与 B 的蒸馏损失同一公式），以及它与 F1 的关系；只用验证集 |

误报与漏检的位置分析沿用预实验的脚本 `experiments/long_run/error_analysis.py`，用 `--runs-root` 和 `--step` 指向正式实验的运行目录。

## 在 AutoDL 上运行（仓库根目录，Linux）

**0. 环境**：把代码传到实例上，然后运行下面的脚本。它在实例上直接下载 X3D-L 权重和 LEVIR-CD 原始压缩包（经 hf-mirror.com 镜像，两者都核对 SHA-256），用 `scripts/prepare_levir.py` 切成 256×256 小图并核对数量，建立 Python 3.11 + torch 2.2.0+cu118 的 conda 环境，并把环境清单写入 `environment_autodl.txt`。不从本机上传数据，因为家用宽带的上传速度太慢。

```bash
bash experiments/official/setup_autodl.sh
conda activate change3d
export FILE_ROOT=/root/autodl-tmp/LEVIR-CD-256
export PRETRAINED=weights/X3D_L.pyth
export RUNS=/root/autodl-tmp/official_runs
```

**1. 门槛测试**：只训练 original 一次，种子用默认的 20261126。

```bash
bash experiments/official/launch.sh original
python experiments/official/gate_test.py --run $RUNS/original   # 训练结束后：只算测试集 clean F1，只能运行一次
```

测速可以先单独跑一小段，例如 200 步，跑完自动退出：

```bash
python experiments/official/train_official.py --arm original --file-root $FILE_ROOT --pretrained $PRETRAINED --output /root/autodl-tmp/speed_test --num-workers 8 --stop-after 200
```

**2. 正式训练**：门槛测试通过后，训练其余 14 次。可以按显卡分配到不同的终端，或不同的 tmux 窗口。

```bash
bash experiments/official/launch.sh mixed wide diverse diverse_new
SEED=20261127 bash experiments/official/launch.sh diverse diverse_new
SEED=20261128 bash experiments/official/launch.sh diverse diverse_new
TEACHER=$RUNS/original/step_80000.pth bash experiments/official/launch.sh distill new_distill
TEACHER=$RUNS/original/step_80000.pth SEED=20261127 bash experiments/official/launch.sh distill new_distill
TEACHER=$RUNS/original/step_80000.pth SEED=20261128 bash experiments/official/launch.sh distill new_distill
```

**3. 评估**：先在验证集上评估全部条件。

```bash
python experiments/official/evaluate.py --runs $RUNS --file-root $FILE_ROOT --pretrained $PRETRAINED
python experiments/long_run/error_analysis.py --runs-root $RUNS --step 80000 --out error_analysis_official
python experiments/official/feature_drift.py --runs $RUNS --file-root $FILE_ROOT --pretrained $PRETRAINED
```

**测试集只在全部运行定稿后评估一次**：

```bash
SEL="original diverse diverse_s20261127 diverse_s20261128 dual dual_s20261127 dual_s20261128"
for V in main extra imagenetc; do
  python experiments/official/evaluate.py --runs $RUNS --select $SEL --step 80000 --split test --views $V \
    --file-root $FILE_ROOT --pretrained $PRETRAINED --out $RUNS/eval_test_$V.json
done
python experiments/official/dual_groups.py --runs $RUNS --split test --out evaluation_test_dual_groups.json
```

2026-12-14 已按上面的命令评估过一次，结果见仓库根目录 README 的"测试集结果"。

## 检查要点

- **方案 A**（diverse_new 和 new_distill）：`history.jsonl` 中的 `degraded_later` 应约占 `degraded` 的 75%；diverse 约为 50%。
- **方案 B**：第 1 步会打印 `distill_ratio_step1` 和 `distill_scale`。如果蒸馏损失与任务损失相差超过 10 倍，按 PLAN.md 3.2 的固定规则统一缩放。各项蒸馏损失记录在 `distill_terms` 中。
- **本机冒烟测试已确认的内容**：
  - 进程数为 0 或 2 时，读出的数据完全一致；
  - 各组的样本完全配对；
  - 中断后续训能正确衔接；
  - 提取特征用的前向函数，与官方 `update_bcd` 的输出完全一致。
