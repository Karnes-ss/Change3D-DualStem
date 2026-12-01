Change3D · LEVIR-CD 全验证集 · 0 / 4 像素配对错位实验

counts.csv 包含全部 1,024 个验证图块，每块两行。shift 为施加给第二期图像的偏移幅度，dx、dy 为单位方向。changed 表示整张 256×256 标注含变化。pilot 表示该图块曾用于先导实验。tn、fp、fn、tp 分别为正确判无变化、误报、漏检、正确检出变化的像素数，对应裁去四边各 16 像素后的 224×224 区域；带 _full 的四列为完整 256×256 区域。

summary.json 存放按组汇总的指标；audit.json 给出重跑先导行及历史未裁边指标的复核结果。core dependencies 为 Python、NumPy、PyTorch、Pillow 和原版 Change3D 的模型依赖；只重新统计已有的 counts.csv 时无需模型或 GPU。

在项目目录解压，保留 work/full_shift 和 work/shift_probe/run 两部分，创建 outputs 目录。
直接用现有逐图计数重新汇总：python work/full_shift/report.py
重新进行推理：将 work/shift_probe/run/protocol.json 的 repo、dataset、pretrained、checkpoint 改为本机实际路径。将已有 work/full_shift/protocol.json 和 scenes/ 移到备份目录后，执行 python work/full_shift/evaluate.py。程序只读验证集；中断后再执行同一命令可复用已完成场景。若更换数据或权重，请在新的空目录开始。
生成案例图：python work/full_shift/examples.py
生成附图网页版：python work/full_shift/report.py
复核及打包：python work/full_shift/audit.py

实验按原始场景对 0 和 4 像素结果配对重复抽样。此前未测的图块与先导样本共享一些原始场景。结果用于单个已有检查点在此数据集上的人工错位压力测试。
