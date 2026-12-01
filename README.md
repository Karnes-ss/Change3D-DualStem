# Change3D-CrossRes

计算机视觉课程期末项目：两期航拍图清晰度不同时，Change3D 的建筑变化检测会漏检多少，以及怎样减少漏检。

本仓库基于 [Change3D](https://github.com/zhuduowang/Change3D)（CVPR 2025，commit `2f51dea`）。原仓库说明见 [README_Change3D.md](README_Change3D.md)。上游没有附带开源许可证，公开发布前请保留来源说明。

## 研究问题

在 LEVIR-CD 上，把其中一期影像降为 2 倍或 4 倍低分辨率（缩小后再放大回原尺寸，建筑位置和标注不变）：

- 只用清晰图训练的模型，新图低清时 F1 明显下降，4 倍时几乎失效；旧图低清的影响小得多。
- 训练时混入低清图（mixed）能补回大部分。
- 本项目要检验的改进（detail）：在 Change3D 前两层计算时序特征差异的位置，先在两期都能看清的尺度上比较，再用较清晰一侧的细节修正范围。推理时需要知道哪一期低清、低了几倍。

## 目录

| 路径 | 内容 |
|---|---|
| `model/` `data/` `scripts/` `utils/` `eval_func/` | Change3D 代码；`model/trainer.py`、`scripts/train_BCD.py` 有本地修改，`scripts/prepare_levir.py` 等为本地新增，见 [REPRODUCTION.md](REPRODUCTION.md) |
| `experiments/long_run/` | **当前方向**：original / mixed / diverse 从 X3D 预训练权重开始各训练 20,000 步（batch 2），每 2,500 步在验证集五种视图上评估（`train_long.py`、`launch.sh`）；退化函数在 `degradations.py`；泛化测试 `generalize.py` |
| `experiments/quality_probe/` | 跨分辨率短训实验（1,000 步续训，含已放弃的 detail 模块） |
| `experiments/full_shift/protocol.json` | 所有实验共用的路径配置（数据集、主干、起始权重、代码根目录） |
| `experiments/` 其余文件夹 | 之前的方向：影像错位（`shift_probe`、`full_shift`）、感知帧一致性与输出一致性（`pf_validation`、`bc_trial`）、切块边缘（`seam_probe`）、配准（`registration_pilot`） |
| `weights/` | X3D-L 主干和 1,000 步起始权重（不进 git） |
| `outputs/` | 各阶段的 HTML 实验报告和论文中文精读（不进 git） |
| `docs/course/` | 课程要求与报告模板（不进 git） |

实验脚本互相引用（`quality_probe` 依赖 `bc_trial`、`seam_probe`、`full_shift`），请保持 `experiments/` 下的相对位置。

## 外部依赖

- Python 环境：`C:\Users\Lenovo\Documents\Codex\2026-11-03\an\work\change3d-env\Scripts\python.exe`（Python 3.11.9，PyTorch 2.2.0+cu118）
- 数据：`D:\CodexData\Change3D\LEVIR-CD-256`（256×256 图块：训练 7,120 / 验证 1,024 / 测试 2,048）
- 换电脑时修改 `experiments/full_shift/protocol.json` 里的路径；起始权重会按其中的 SHA-256 校验。

## 当前进度（2026-12-01）

跨分辨率第一轮（种子 20261125）：original / mixed / detail 三组各训练 1,000 步，全部 1,024 对验证图块已评估，汇总在 `experiments/quality_probe/scale_trial/summary_20261125.json`。

- mixed 相对 original：四种单侧低清条件平均 F1 +14.58（场景 bootstrap 95% 区间 [10.57, 17.85]），但两张清晰时 F1 −4.84，主要是召回率下降。
- detail 相对 mixed：四种单侧低清条件平均 F1 −1.01（[−1.31, −0.72]），五种条件全部略低。

detail 模块暂停。第二个种子不再跑。2,048 对测试图保留给定稿方案。

加长对照（2026-11-27 04:08 两组都已完成）。第 20,000 步验证集 F1（original → mixed）：clean 90.07 → 89.68，old_2x 87.97 → 89.49，new_2x 84.83 → 89.20，old_4x 73.15 → 88.68，new_4x 5.28 → 86.77。训练充分后，混入低清图在清晰图上的代价只剩 −0.39；单种子，测试集未用。

泛化测试（`experiments/long_run/generalize.py`，结果在 `generalization.json`）：只退化一期、训练时没见过的退化下，新图 3x / bicubic 4x / 高斯模糊时 mixed 仍有 86–88；新图 8x 只有 44.07（original 1.97）；JPEG q20 与噪声 σ20 时 mixed 不比 original 好（−0.3 到 −1.8），新图加噪声时两组都只有约 76–78。

下一组 diverse（待训练）：与 mixed 使用同一批“干净/退化”图对和同一期，但退化的那一期改为随机退化链：模糊 σ 0.5–2（概率 0.4）→ 缩小 1.5–6 倍，核随机为 area/bilinear/bicubic（0.8）→ 噪声 σ 1–15（0.4）→ JPEG 质量 30–95（0.4），至少做一步（`degradations.CHAIN`）。8 倍、噪声 σ20、JPEG q20 都在训练范围之外，用来检验能否泛化到没见过的强度。

运行方式（Git Bash，仓库根目录）：

```bash
bash experiments/long_run/launch.sh diverse
python experiments/long_run/generalize.py
```

第一条训练 diverse（不带参数时训练 original、mixed；已完成的组会跳过），中断后自动从 `latest.pth` 续训，学习曲线写在 `experiments/long_run/runs/<arm>/history.jsonl`。第二条在验证集上比较所有已训练完的组，结果写入 `experiments/long_run/generalization.json`。

重新汇总第一轮：

```bash
python experiments/quality_probe/score_scale.py --seeds 20261125
```

注意：起始权重只训练了 1,000 步（batch 2），论文为 80,000 步（batch 16），本地基线 F1 约 78–84%，论文为 91.82%。正式结论前需要至少一个充分训练的基线。
