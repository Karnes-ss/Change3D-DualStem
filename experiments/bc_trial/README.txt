Change3D 感知帧一致性短训：B / C 对照

run/B/final.pth 和 run/C/final.pth 是分别续训 1,000 步后的模型 state_dict。
run/schedule.json 保存两组共享的逐步训练清单，run/下各组 history.json 保存实际训练曲线和前 32 步的梯度诊断。validation.csv 为每张验证图、每种偏移的混淆计数。summary.json 为按场景配对计算的结果。recheck.json 为从 CSV 独立汇总的全验证集像素 F1、IoU（百分数）。

维持本包的目录结构。在相同项目中可直接执行以下命令，python 使用安装了原版 Change3D 所需依赖的环境。若换电脑，请更新 work/full_shift/protocol.json 中的数据集、Change3D 源代码、X3D-L 主干、最初 1,000 步检查点的路径。核对 SHA256。模型源码、原始训练数据及起始权重属于外部依赖。本机推理和续训使用 CUDA 与 FP32。只重新读取 validation.csv 和 summary.json 时无需显卡。

从头重做训练时，把已有 work/bc_trial/run 重命名备份。在项目根目录运行：
python work/bc_trial/train_pair.py --device cuda --arm B
python work/bc_trial/train_pair.py --device cuda --arm C
python work/bc_trial/evaluate.py --device cuda --arm B
python work/bc_trial/evaluate.py --device cuda --arm C
python work/bc_trial/report.py
python work/bc_trial/package.py

Windows 本机可用 launch.ps1 顺序调度训练与验证，并监控空闲 GPU。上面命令中的训练/评估脚本也支持 --device cpu，正式结果来自指定相同设备的成对运行。

两组从同一个本地 1,000 步模型起步，重置 Adam 优化器。训练图对的原始、错位版本都接受固定在第一期坐标系的人工标注监督。唯一的目标函数差别为 C 加入权重 0.1 的感知特征一致性，原图分支的目标特征停止梯度。两组使用同一阈值、裁边区域与验证清单。本轮只用一个训练随机种子，结果适用于验证集上的人工平移。测试集留作方案确定后的独立评估。
