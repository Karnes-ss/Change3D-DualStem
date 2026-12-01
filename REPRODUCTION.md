# Change3D 本地复现说明

本项目以官方提交 `2f51deae1b23f444b4ed5e5262d8884769c0d46f` 为起点。当前工作是 LEVIR-CD 的二值建筑变化检测试跑；短训练结果不能视作原文完整复现。

## 已做的工程修正

- `model/trainer.py`：预训练加载失败立即停止，防止误用随机初始化模型。
- `scripts/train_BCD.py`：每轮用验证集选择模型，最终才评估测试集。
- 新增 `scripts/reproduce_bcd.py`：沿用官方 Trainer、BCDTransforms 和 BCEDiceLoss；支持精确步数、独立输出目录、显存记录、验证集选模型、可视化和检查点。
- 模型结构、差分增强、归一化、数据增强和 BCE+Dice 训练目标保持官方实现。

新脚本的随机采样顺序、训练循环和日志实现与官方不同；这些应列入复现差异，不能宣称逐比特复现。

## 环境与数据位置

- 独立 Python：`C:\Users\Lenovo\Documents\Codex\2026-11-03\an\work\change3d-env\Scripts\python.exe`
- Python 3.11.9；PyTorch 2.2.0+cu118；torchvision 0.17.0+cu118；其余直接依照官方 requirements.txt 安装。
- 完整依赖清单：工作区 outputs 中的 `Change3D_环境锁定.txt`。
- 主干权重：工作区 `work/change3d-weights/X3D_L.pyth`。
- 原始压缩包：`D:\CodexData\Change3D\archives`。
- 处理后数据：`D:\CodexData\Change3D\LEVIR-CD-256`。

LEVIR-CD 使用 TorchGeo 指向的 Hugging Face 镜像及固定版本，下载脚本校验 SHA256。不是 LEVIR-CD+。保留 train/val/test，分别将 445/64/128 对 1024×1024 原图切成 7120/1024/2048 对 256×256 图块。每组三张图按相同坐标切块。

少量原始标签含 0/255 之间的灰度值。保存切块时保留原值；训练沿用官方归一化，所有正值映射为变化类，未擅自改成 127 阈值。

## 可重跑步骤

以下命令在 Change3D 仓库根目录执行。激活独立环境后，`python` 应指向上面的 Python 路径。

```powershell
python scripts/prepare_levir.py --archives D:/CodexData/Change3D/archives --download --output D:/CodexData/Change3D/LEVIR-CD-256
python scripts/verify_levir.py --archives D:/CodexData/Change3D/archives --data D:/CodexData/Change3D/LEVIR-CD-256 --output ../outputs/data_verification_next.json
```

显存检查使用新目录，避免覆盖已有结果：

```powershell
python scripts/reproduce_bcd.py --file-root D:/CodexData/Change3D/LEVIR-CD-256 --pretrained ../work/change3d-weights/X3D_L.pyth --output ../outputs/change3d_profile_next --profile-only --profile-batches 1 2 4 --train-limit 16 --val-limit 16
```

1000 步短训练；不读取测试集进行评估：

```powershell
python scripts/reproduce_bcd.py --file-root D:/CodexData/Change3D/LEVIR-CD-256 --pretrained ../work/change3d-weights/X3D_L.pyth --output ../outputs/change3d_pilot_next --steps 1000 --batch-size 2 --eval-every 500 --log-every 50
```

原文的训练预算是 batch=16、80000 步。当前 batch=2 的短训练只检查工程和初步学习能力；即便同样训练 80000 步，样本曝光量仍与原文不同。完整复现需另开实验并明确处理批量差异，不能只延长现有短训练就当作完全一致。

`--resume` 用于恢复**同一预算、同一配置、同一输出目录**中的 `latest.pth`，不可用于悄悄改变学习率日程。最终方案锁定后才使用 `--final-test`；默认仅评估验证集。

## 输出解释

- `config.json`：配置、版本、显卡和实际数据量。
- `profile.json`：真实数据的前向、反向、更新及显存检查。
- `history.jsonl`：训练损失与验证集指标；F1 和 IoU 范围为 0–1。
- `best_validation.json`：按验证集 F1 选择的最佳时刻。
- `best_model.pth` / `latest.pth`：最佳模型与可恢复状态。
- `val_samples_step_*`：前图、后图、标签、预测和错误图；红色为误检，蓝色为漏检。
- `result.json`：本次运行完成状态；没有 `test` 字段即未进行测试集评估。

## 来源

- [官方代码](https://github.com/zhuduowang/Change3D)
- [论文](https://arxiv.org/html/2503.18803v1)
- [TorchGeo 的数据来源及校验定义](https://github.com/microsoft/torchgeo/blob/main/torchgeo/datasets/levircd.py)
- [LEVIR-CD 镜像固定版本](https://huggingface.co/datasets/satellite-image-deep-learning/LEVIR-CD/tree/6a6bb0a5b389403d81c05e33bf08bc0b9e5f13a6)
