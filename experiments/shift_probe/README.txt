Change3D 配准偏移预实验
结果：run/tiles.csv 为 123 个全零标注瓦片，run/positive.csv 为含真实变化的验证子集；statistics.json 保存汇总。按文件名和场景可追溯。npz 文件为真实无变化标注组在 0/4 像素时的预测，使用 np.unpackbits 后 reshape(256,256)。
运行：将本包解压到项目的 work/shift_probe 目录（保持此层级），在项目根目录执行下列命令，先创建 outputs 文件夹。仅访问 LEVIR-CD 的 val。需配套 Change3D 项目、训练后的 BCD 权重和 X3D-L 主干权重。模型脚本使用原项目的 torch 环境，registration.py 使用 OpenCV，report.py 使用 NumPy、matplotlib、SciPy 和 Pillow。
在项目工作目录执行（用真实文件位置替换占位符）：
python work/shift_probe/diagnose.py --repo <Change3D_repo> --checkpoint <best_model.pth> --pretrained <X3D_L.pyth> --dataset <LEVIR-CD-256> --output work/shift_probe/run
python work/shift_probe/positive.py work/shift_probe/run
python work/shift_probe/registration.py --dataset <LEVIR-CD-256> --output work/shift_probe/run
python work/shift_probe/corrected.py work/shift_probe/run
python work/shift_probe/report.py
protocol.json 记录本次实际路径、固定种子与正例文件清单；移到别的电脑时请重新生成 protocol.json。statistics.json 中的 95% 区间按场景重采样。模型阈值与自动校正规则均在对应评估前确定，未用测试集。run/registration.csv 为仅靠图像估计的平移，run/corrected.csv 为应用校正后模型的混淆计数。run/positive_masks 中的预测解包后 reshape(224,224)，.aligned 后缀表示实际执行过非零校正。
