"""Build the offline reading copy after both CPU checks have completed."""
import base64
import csv
import json
from html import escape
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

here = Path(__file__).resolve().parent
run = here/"run"
out = here.parents[1]/"outputs"
out.mkdir(exist_ok=True)
f = json.loads((run/"feature_summary.json").read_text(encoding="utf8"))
s = json.loads((run/"smoke.json").read_text(encoding="utf8"))
assert s["checks"]["passed"] and s["steps_per_arm"]==3 and f["stage_index"]==s["stage_index_zero_based"]==1
assert s["checkpoint_sha256"]==f["checkpoint_sha256"]
assert all(r["reflection_verified"] and r["scored_area_uses_real_pixels"] and r["one_reference_t1_and_label_for_both_views"] for r in s["tiles"])
def pic(name, desc):
    bits=(run/name).read_bytes()
    return f'<img loading="lazy" alt="{escape(desc)}" src="data:image/png;base64,{base64.b64encode(bits).decode()}">'

groups=f["by_group"]
def fmt(value):
    return "无可比较图块" if value is None else f"{value:.4f}"

rows=[]
for key,title in (("changed","含建筑变化"),("nochange","无变化标注")):
    group=groups[key]
    for measure,label in (("contrast","新增错误 对 两次都判对"),("fp_contrast","新增误报 对 一直判对的背景"),("fn_contrast","新增漏检 对 一直判对的变化")):
        stat=group[measure]
        rows.append(f'<tr><td>{title}（{group["tiles"]} 块）</td><td>{label}</td><td>{stat["above_zero"]} / {stat["eligible_tiles"]}</td><td>{fmt(stat["median"])}</td></tr>')
cases=[]
for key,title in (("drop","错位后检测较差的样本"),("stable","检测分数相对稳定的样本"),("nochange","无建筑变化标注的样本")):
    c=f["cases"][key]
    score=f'，单块 F1 变化 {c["delta_f1"]:+.2f} 个百分点' if key!="nochange" else ""
    cases.append(f'<h3>{title}</h3><p>{escape(c["tile"])}，位移（{c["dx"]}, {c["dy"]}）像素{score}。新增误报 {c["new_fp"]} 像素，新增漏检 {c["new_fn"]} 像素。</p>'+pic(c["png"],title))
    if key=="stable" and c["tile"]=="val_36_r2_c0.png":
        cases.append("<p>这个按预设规则抽到的例子在评分区只剩 1 个变化像素，两次都漏掉了。两次 F1 均为 0，错位后还是出现了新的误报，所以单看 F1 差值容易误判。</p>")
if (run/"supplement.json").exists():
    ex=json.loads((run/"supplement.json").read_text(encoding="utf8"))
    cases.append(f'<h3>补充：两次都能检出建筑、分数也稳定的例子</h3><p>为便于观察，在同一批 24 块里，限定评分区至少有 100 个变化像素且两次单块 F1 均不低于 50%，再取 F1 绝对变化最小的图块。这一事后补充不参与重新抽样。{escape(ex["tile"])} 的单块 F1 从 {ex["baseline_f1"]:.2f}% 变为 {ex["shift_f1"]:.2f}%。</p>'+pic(ex["png"],"两次都能检出的稳定样本"))
with (run/"feature_tiles.csv").open(encoding="utf8",newline="") as stream:
    features=list(csv.DictReader(stream))
assert len(features)==36
seeds=s["checks"]
gradient_pct=100*seeds["extra_regularizer_gradient_norm"]/seeds["base_gradient_norm"]
sample=groups["changed"]["contrast"]
normalized=f["normalized_by_group"]["changed"]["contrast"]
numerals="、".join(f'{r["dx"]:+d}/{r["dy"]:+d}' for r in s["tiles"])
html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Change3D 感知帧验证</title><style>*{{box-sizing:border-box}}body{{max-width:1050px;margin:0 auto;padding:24px 4vw 60px;font:17px/1.75 'Microsoft YaHei',sans-serif;background:#fafbf8;color:#1e342e}}h1,h2,h3{{line-height:1.4}}h2{{margin-top:1.65em}}table{{border-collapse:collapse;min-width:580px;width:100%}}td,th{{padding:.45em .65em;border-bottom:1px solid #bdcfc5;text-align:left}}img{{display:block;width:100%;height:auto}}.scroll{{overflow-x:auto}}small{{color:#51685d}}</style>
<small>LEVIR-CD · 本地 1,000 步权重 · 单线程 CPU</small><h1>轻微错位时，Change3D 感知帧的特征在哪里变了？</h1>
<p>选取 24 个有变化、12 个无变化的验证图块。对同一地点，把第二期图像向一个方向平移 4 像素，分别观察编码器第二阶段的中间感知帧和最终预测。每组内每个源场景只抽一个图块，两个组可以来自相同场景。抽样使用固定种子，未按错误大小筛选整组。</p>
<p>在有建筑变化且能比较的 {sample["eligible_tiles"]} 个图块中，有 <b>{sample["above_zero"]} 个</b>在新增错误区域的平均特征变化大于两次都预测正确的区域。下表还把误报与漏检分开比较，避免把建筑和背景混在一起。</p>
<div class="scroll"><table><tr><th>图块</th><th>图内对照</th><th>前者更亮 / 可比较图块</th><th>均值差的中位数</th></tr>{''.join(rows)}</table></div>
<p>“新增错误”指原图上判对、错位后判错的像素。每个位置的亮度取两次感知特征在各通道上差值的均方根。感知特征一张有 {f["feature_channels"]} 个通道，空间网格为 {f["grid_shape"][0]} × {f["grid_shape"][1]}，铺回原图后，每个格子覆盖多个像素。四边各裁 16 像素。图块缺少对照像素时跳过对应统计。</p>
<p>另外按 C 组实际使用的距离再算了一次：先把每处特征向量归一化，再比较两次向量的方向。含变化图块中，新增错误区域的方向差大于稳定正确区域的有 {normalized["above_zero"]}/{normalized["eligible"]} 个。这一项更贴近拟议训练目标。</p>
<p>热力图与错误位置的重合只能提示关联。建筑边缘的纹理本来就容易随位移变化；网络其他层也参与预测。与之前双线程全验证集计算比较，抽样图块各项混淆计数的最大绝对差为 {f["max_count_disagreement"]} 个像素。</p>
<h2>对照图</h2><p>从左到右是前期图、后期图、移动后的后期图、变化标注、特征差异热力图、新增错误图。热力图浅黄表示变化大，所有案例共用色标。最右列橙色为新增误报，蓝色为新增漏检。第一个案例取样本中 F1 变化的第 10 百分位附近，第二个取绝对变化最小的含变化样本，第三个取随机抽到的第一个无变化样本。</p>{''.join(cases)}
<h2>平移和标注核对</h2><p>在训练集抽取两个有变化图块和一个无变化图块，分别施加水平/垂直位移 {numerals} 像素。另用整数坐标独立计算移动后的每个像素，并核对原图、标注与评分区域。三组检查通过。下图青框为参与评分的区域。</p>{pic("data-check.png","三组训练图对的平移与固定参考标注")}
<h2>B、C 两组训练各 3 步</h2><p>B 组用人工标注给原图和错位图分别评分。C 组用完全相同的图对和损失，再对第二阶段感知特征施加一致性要求，权重为 {s["consistency_weight"]}。两组从相同权重出发，均使用 Adam，学习率 {s["learning_rate"]}。原图特征只作参考，一致性项通过错位分支更新参数。主任务的监督仍用于两个分支。</p>
<p>在第二阶段增强层的权重上，第一步附加项独立求导得到梯度范数 <b>{seeds["extra_regularizer_gradient_norm"]:.6g}</b>。实际 C 梯度减 B 梯度的范数为 {seeds["observed_gradient_difference_norm"]:.6g}，与单独求导结果的残差范数为 {seeds["gradient_identity_residual_norm"]:.3g}。第 3 步后，两组该层权重差范数为 {seeds["step3_parameter_difference_norm"]:.6g}。这验证了新增要求确实改变参数更新。</p>
<p>这一训练图块和这层权重的第一步中，附加项梯度大小约为原任务梯度的 {gradient_pct:.2f}%。该比例衡量训练信号的相对强度；它不能换算成 F1 收益。正式比较可同时记录多批次梯度比例、原图 F1 和错位图 F1，再判断这项指导的实际收益。</p></html>"""
(out/"Change3D-感知帧验证.html").write_text(html,encoding="utf8")
with ZipFile(out/"Change3D-感知帧验证-实验明细.zip","w",ZIP_DEFLATED) as z:
    for p in [here/n for n in ("features.py","smoke.py","run_when_idle.ps1","report.py")]+[here.parent/"full_shift"/n for n in ("counts.csv","protocol.json")]+list(run.glob("*")):
        if p.is_file():
            z.write(p,p.relative_to(here.parents[1]).as_posix())
