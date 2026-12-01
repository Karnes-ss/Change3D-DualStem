"""Create the local Chinese results page with fixed, label-selected validation examples."""
import argparse
import base64
from html import escape
import io
import json
from pathlib import Path

from score_resolution import HERE, RUN, VIEWS, read
import numpy as np
from PIL import Image

LABELS = {"initial":"续训前", "clean_only":"只用原图训练", "augmentation":"普通模糊增强",
          "perception":"增强＋感知帧指导"}
VIEW_LABELS = {"clean":"两张原图", "low_t2":"第二张降 2 倍", "low_t1":"第一张降 2 倍",
               "both_2x":"两张都降 2 倍", "low_t2_4x":"第二张降 4 倍"}
ARM_ORDER = ("clean_only","augmentation","perception")


def image_tag(im, alt):
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    return f'<img src="data:image/png;base64,{data}" alt="{escape(alt)}" width="256" height="256">'


def delta_text(x):
    return f"{x:+.2f}"


def result_section(result, earlier=False):
    split_name = "验证集" if result["split"]=="val" else "独立测试集"
    scores = result["scores"]
    seeds = result["seeds"]
    comparison = result["comparisons"]["perception_minus_augmentation/low_t2"]
    lo, hi = comparison["paired_scene_ci95_pp"]
    individual = "、".join(delta_text(v) for v in comparison["per_seed_pp"])
    note = (f'在主实验中，第二张图的长宽各缩小一半再放回原尺寸。感知帧指导相对普通增强的 F1 差为'
            f' {individual} 个百分点，平均 {delta_text(comparison["mean_pp"])} 个百分点。'
            f'按原始场景配对抽样的 95% 区间为 [{lo:+.2f}, {hi:+.2f}]。')
    augment = result["comparisons"].get("augmentation_minus_clean_training/low_t2")
    if augment:
        differences = "、".join(delta_text(v) for v in augment["per_seed_pp"])
        note += (f'在相同训练预算下，把部分原图换成单侧低清图，两次相对只用原图训练的差值为'
                 f' {differences} 个 F1 百分点，平均 {delta_text(augment["mean_pp"])} 个点。')
    rows=[]
    for key in ["initial"]+[f"{s}/{a}" for s in seeds for a in ARM_ORDER if f"{s}/{a}" in scores]:
        seed, arm = key.split("/") if "/" in key else ("—",key)
        row=scores[key]
        vals="".join(f'<td>{row[v]["F1"]:.2f}</td>' for v in VIEWS)
        rows.append(f'<tr><th>{LABELS[arm]}</th><td>{seed}</td>{vals}<td>{row["low_t2"]["IoU"]:.2f}</td></tr>')
    headers="".join(f'<th>{VIEW_LABELS[v]}</th>' for v in VIEWS)
    table=(f'<div class="scroll"><table><thead><tr><th>训练方式</th><th>随机种子</th>{headers}'
           f'<th>第二张降 2 倍<br>IoU</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>')
    objects=[]
    for s in seeds:
        for arm in ARM_ORDER:
            key=f"{s}/{arm}"
            if key not in scores:
                continue
            stat=result["connected_components"][key]["low_t2"]
            objects.append(f'<tr><th>{LABELS[arm]}</th><td>{s}</td><td>{scores[key]["low_t2"]["Recall"]:.2f}%</td>'
                           f'<td>{stat["small_hits"]} / {stat["small_gt"]}（{stat["small_recall_percent"]:.2f}%）</td></tr>')
    heading = f'前一轮单倍率训练的{split_name}结果' if earlier else f'{split_name}结果'
    return (f'<section><h2>{heading}</h2><p>{result["scene_count"]} 个原始场景，'
            f'{result["tile_count"]:,} 对图块。{note}</p><h3>像素 F1（%）</h3>{table}'
            '<p class="small">F1 同时考虑误报和漏报。IoU 是预测变化区域与人工标注的交并比。'
            '两项分数都按全部图块的像素合计计算，越高越好。区间反映场景抽样的不确定性。</p>'
            '<h3>漏掉了多少小片变化区域</h3><div class="scroll"><table><thead><tr><th>训练方式</th><th>随机种子</th>'
            '<th>变化像素召回率</th><th>找回的小区域 / 标注小区域</th></tr></thead><tbody>'
            +''.join(objects)+'</tbody></table></div><p class="small">先拼回 1024×1024 的原始场景，再把相邻变化像素连成区域。'
            '面积不超过 256 个像素列为小区域，与预测一对一匹配且 IoU 至少 0.5 算找回。相连的建筑有时会形成同一个区域。</p></section>')


def order_section(result):
    initial = result.get("initial_reference")
    entries = [("起始模型 · 作者的数据增强（1 个种子）", initial)] if initial else []
    entries.extend((LABELS[key]+"续训（2 个种子的均值）", result["arms"][key]) for key in ("clean_only","augmentation"))
    rows = []
    for label, model in entries:
        means = model["means"]
        for order, cells in (("早期→晚期", ("clean_forward", "early_first", "late_second")),
                             ("晚期→早期", ("clean_reverse", "early_second", "late_first"))):
            scores = "".join(f'<td>{means[cell]["F1"]:.2f}</td>' for cell in cells)
            later_recall = means[cells[2]]["Recall"]
            rows.append(f'<tr><th>{label}</th><td>{order}</td>{scores}<td>{later_recall:.2f}%</td></tr>')
    augmentation = result["arms"]["augmentation"]["contrasts"]
    native = augmentation["early_minus_late_native"]["F1"]
    lo, hi = native["paired_scene_ci95_pp"]
    reversed_drop = augmentation["reverse_minus_forward_same_late_low"]["F1"]
    intro = (f'把同一对照片前后互换，被降分辨率的始终是同一天的那张照片，地面位置和人工标注都相同。'
             f'“晚期低清”只指拍摄日期较晚的影像变糊。比较使用 {result["scenes"]} 个完整验证场景的 '
             f'{result["tiles"]:,} 对图块。')
    reference_note = ""
    if initial:
        values = initial["means"]
        reference_note = (f'起始模型只训练了 1,000 步，但调用了作者原版图像变换。按正常顺序输入时，'
                          f'两期清晰的 F1 为 {values["clean_forward"]["F1"]:.2f}，晚期低清为 '
                          f'{values["late_second"]["F1"]:.2f}。在同样的晚期低清图上换序后为 '
                          f'{values["late_first"]["F1"]:.2f}。')
    return ('<section id="order"><h2>同一张照片变糊，放在前面和后面有什么区别？</h2>'
            f'<p>{intro}</p><div class="scroll"><table><thead><tr><th>训练方式</th><th>送入顺序</th>'
            '<th>两期清晰 F1</th><th>早期低清 F1</th><th>晚期低清 F1</th><th>晚期低清时的变化像素召回率</th>'
            f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
            f'<p>{reference_note}两组续训固定按日期顺序读图。在普通低清增强组，保持晚期照片低清再交换前后位置，'
            f'F1 平均下降 {-reversed_drop["mean_pp"]:.2f} 个百分点。这个差值描述本地固定顺序续训后的模型。</p>'
            f'<p>按正常日期顺序输入，普通增强组在早期低清和晚期低清之间的 F1 差已缩小到 {native["mean_pp"]:.2f} 个百分点，'
            f'按原始场景配对抽样的 95% 区间为 [{lo:+.2f}, {hi:+.2f}]。两期影像也有内容和拍摄条件的差异，'
            '这些数字无法单独确定是哪种差异造成了漏检。</p>'
            '<p class="small">F1 同时考虑误报和漏报。召回率指所有标注为变化的像素中，被模型找回的比例。'
            '不确定性来自对 64 个场景的 10,000 次配对重抽样，训练种子固定。独立测试集保留至方法定稿。</p></section>')


def proposal_section(completed=False):
    section = '''<section id="research"><h2>基于原论文，项目值得改哪一步？</h2>
<p>历史底图可能比新拍的照片粗，也可能有清晰旧图、只有低清的新图。两期屋顶的纹理或边线会因此不同，即使建筑根本没变。Change3D 用两期图像和一张可学习的中间帧提取变化，原论文报告了标准建筑变化检测成绩。正文和补充材料没有分别报告同一场景哪一期变低清时的结果。<a href="https://arxiv.org/html/2503.18803v1#S3.SS2">Change3D 原文</a> · <a href="https://levir.buaa.edu.cn/static/pdfs/2023_hao_chen_cd.pdf">两种清晰度组合的应用背景</a></p>
<p>官方二值检测代码训练时已以 50% 的概率交换两期照片。我们的后续短训固定按拍摄顺序读图，因此研究的主问题是低清照片造成的漏检；换序用来检查训练流程对结果的影响。2026 年的 PromptCD 在另一个建筑变化数据集上也测过换序，其补充材料 B 节还报告部分模型的正序、倒序性能存在取舍。<a href="https://github.com/zhuduowang/Change3D/blob/2f51deae1b23f444b4ed5e5262d8884769c0d46f/data/transforms.py#L116-L125">官方训练变换</a> · <a href="https://crabwq.github.io/pdf/2026%20PromptCD_Final.pdf">PromptCD 原文及补充实验</a></p>
<h3>拟尝试的改法</h3>
<p>官方实现会逐位置计算前、后两期特征的绝对差，再把差异加入中间的感知帧（perception frame）。第一版只改浅层的这一步。先把清晰照片的特征按低清照片的尺度平滑，在两边能比较的尺度上判断哪里可能变化；再让模型按这个判断给清晰一侧的屋顶边缘分配权重，作为原预测的一项修正。变化可能性较低的地方仍保留原预测通路。训练和评估都只用实际给模型的两张图，模拟倍率可直接计算，实际应用时需要影像分辨率信息。<a href="https://github.com/zhuduowang/Change3D/blob/2f51deae1b23f444b4ed5e5262d8884769c0d46f/model/trainer.py#L87-L107">官方差分实现</a></p>
<p>Ning 等在同一研究问题上分析过两期细节信息的不同作用，并在 LEVIR-CD 的 4 倍分辨率差上检验了频域方法。Hao 等通过把清晰图降采样来学习跨分辨率可比较的表征。前者提供了保留可见细节的依据，后者提供了统一比较尺度的依据。这里拟检验的是两者启发下对 Change3D 感知帧的一处改动，新增收益仍待实测。<a href="https://doi.org/10.1109/TGRS.2025.3590023">Ning 等，IEEE TGRS 2025</a> · <a href="https://doi.org/10.1016/j.patcog.2026.113053">Hao 等，Pattern Recognition 2026</a></p>
<h3>怎样判断这项改动有用</h3>
<p>依次比较采用作者数据增强的 Change3D、在此基础上随机给其中一期降低 2 或 4 倍分辨率的 Change3D，以及用同一批训练数据和增强再加入上述改动的模型。三组用相同起点、图块、更新步数和随机种子。把原图、早期低清和晚期低清分开评估，同时看 F1、小变化区域找回数和无变化场景中的误报。当前的普通增强只训练过 2 倍退化，在 4 倍退化时低分可能有一部分来自没见过这一倍率，因而对照组也需要训练 4 倍。</p>
<p>如果统一到较粗的尺度后小屋顶完全消失，任何边界修正都可能失效。用原有标注拼回整幅场景，对面积不超过 256 像素的小区域单独计数，可以检查这个风险。用正常拍摄顺序下的改善判断项目价值，换序作为额外诊断；只在倒序上改善时，将结论限定为换序稳定性。</p></section>'''
    if completed:
        section = section.replace("拟尝试的改法", "这一轮实验的设计依据")
        section = section.replace("这里拟检验的是两者启发下对 Change3D 感知帧的一处改动，新增收益仍待实测。",
                                  '本轮据此改动了 Change3D 的感知帧。<a href="#scale-results">查看实测结果</a>。')
    return section


def error_image(truth, mask):
    rgb = np.zeros((*truth.shape,3),dtype=np.uint8)
    rgb[:] = (23,31,39)
    rgb[truth&mask] = (63,171,140)
    rgb[~truth&mask] = (240,157,60)
    rgb[truth&~mask] = (174,130,229)
    return Image.fromarray(rgb)


def examples_section(seed):
    from screen import lower_resolution, rgb
    import torch
    torch.set_num_threads(1)
    paths=read(HERE.parent/"full_shift"/"protocol.json")
    data=Path(paths["dataset"])/"val"
    examples=read(RUN/"val_examples.json")
    titles={"sparse":"少量变化", "substantial":"大片变化", "empty":"没有标注变化"}
    buttons=[]
    panels=[]
    for i,kind in enumerate(titles):
        name=examples[kind]
        with Image.open(data/"t1"/name) as im:
            original=im.convert("RGB")
        b=lower_resolution(rgb(data/"t2"/name,"cpu"),2)[0].permute(1,2,0)
        degraded=Image.fromarray(((b+1)*127.5).round().clamp(0,255).byte().numpy())
        with Image.open(data/"label"/name) as im:
            truth=np.asarray(im.convert("L"))>0
        images=[("第一张原图",original),("第二张低清图",degraded),
                ("人工标注",Image.fromarray(truth.astype(np.uint8)*255))]
        for arm in ("augmentation","perception"):
            with Image.open(RUN/str(seed)/arm/"val"/"examples"/name) as im:
                mask=np.array(im.convert("L"))>0
            images.append((LABELS[arm],error_image(truth,mask)))
        cards=''.join(f'<figure>{image_tag(im,f"{name} {label}")}<figcaption>{label}</figcaption></figure>'
                      for label,im in images)
        hidden='' if i==0 else ' hidden'
        pressed="true" if i==0 else "false"
        buttons.append(f'<button type="button" data-target="e{i}" aria-controls="e{i}" aria-pressed="{pressed}">{titles[kind]}</button>')
        panels.append(f'<div class="case" id="e{i}"{hidden}><p>{name} · 标注变化像素 {int(truth.sum()):,}</p><div class="images">{cards}</div></div>')
    return ('<section><h2>同一对图的预测对照</h2>'
            f'<p>以下图块按文件名的固定散列顺序和人工标注面积选取，展示随机种子 {seed} 的验证集预测。</p>'
            '<div class="tabs">'+''.join(buttons)+'</div>'+''.join(panels)
            +'<p class="legend"><span class="tp">● 命中</span><span class="fp">● 误报</span><span class="fn">● 漏检</span></p></section>')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation",type=Path)
    parser.add_argument("--test",type=Path)
    parser.add_argument("--scale-summary",type=Path)
    args=parser.parse_args()
    val=read(args.validation)
    assert val["split"]=="val"
    results=[val]
    if args.test:
        test=read(args.test)
        assert test["split"]=="test" and test["seeds"]==val["seeds"]
        results.append(test)
    scale_directory=HERE/"scale_trial"
    scale_file=args.scale_summary or scale_directory/"summary.json"
    if not scale_file.is_file() and args.scale_summary is None:
        scale_file=scale_directory/f'summary_{val["seeds"][0]}.json'
    if args.scale_summary is not None and not scale_file.is_file():
        raise FileNotFoundError(scale_file)
    content=""
    if scale_file.is_file():
        from scale_report import section
        study=read(scale_file)
        assert study["split"] == "val" and set(study["seeds"]).issubset(val["seeds"])
        data=Path(read(HERE.parent/"full_shift"/"protocol.json")["dataset"])/"val"
        content=section(study,scale_directory,data,read(RUN/"val_examples.json"),image_tag,error_image)
    content+=''.join(result_section(r, earlier=scale_file.is_file()) for r in results)
    order_file=RUN/"order_diagnostic"/"summary.json"
    if order_file.is_file():
        order=read(order_file)
        assert order["split"] == "val" and order["seeds"] == val["seeds"]
        content+=order_section(order)+proposal_section(scale_file.is_file())
    content+=examples_section(val["seeds"][0])
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Change3D 跨分辨率实验</title><style>
*{box-sizing:border-box}body{margin:0;background:#f5f7f5;color:#182d30;font:16px/1.65 "DM Sans","Microsoft YaHei",sans-serif}
main{max-width:1170px;margin:auto;padding:38px 28px 58px}header{border-bottom:3px solid #327569;padding-bottom:13px}
h1{font-size:clamp(1.7rem,4vw,2.65rem);line-height:1.24;margin:.2em 0}h2{font-size:1.48rem;margin:0 0 .4em}
h3{font-size:1.06rem;margin:1.3em 0 .5em}section{margin-top:24px;background:white;border:1px solid #d7e1df;border-radius:12px;padding:22px}
p{margin:.45em 0 .85em}.small,figcaption,.case>p{color:#465e60;font-size:.88rem}.scroll{overflow-x:auto}a{color:#225e57;text-underline-offset:2px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}th,td{text-align:right;padding:7px 10px;border-bottom:1px solid #d9e4e1}
thead th{background:#e7f1ee;font-size:.84rem}th:first-child{text-align:left}.tabs,.legend{display:flex;gap:.7em;flex-wrap:wrap;margin:.8em 0}
button{border:1px solid #548279;color:#22564e;background:white;border-radius:6px;padding:7px 12px;font:inherit;cursor:pointer}
button[aria-pressed=true]{background:#285d54;color:white}.images{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:9px}
figure{margin:0}img{display:block;width:100%;height:auto;border-radius:4px}figcaption{margin-top:4px}
details{margin:.8em 0}summary{cursor:pointer;color:#205e53;font-weight:600}details>summary+.images,details>summary+.scroll{margin-top:.6em}
.tp{color:#23735d}.fp{color:#9a5807}.fn{color:#7441a5}@media(max-width:720px){main{padding:20px 10px}section{padding:14px}.images{grid-template-columns:repeat(2,1fr)}}
</style><main><header><h1>Change3D 跨分辨率建筑变化检测</h1><p>用同一批 LEVIR-CD 航拍图，比较两期清晰度不一致时的漏检和误报。</p></header>'''
    html+=content+'''<section><h2>前一轮教师指导实验的训练方法</h2><p>两组学生从同一份已训练 1,000 步的本地权重出发，各续训 1,000 步。每个种子使用相同的图块和顺序。普通增强和感知帧指导都使用 500 对清晰图、250 对第一期低清图及 250 对第二期低清图。另列的只用原图训练组使用相同的图块和更新次数。</p>
<p>教师使用固定的起始权重，看两张清晰图。学生在低清图对上把第二阶段的感知帧特征按 2×2 区域求平均，与教师在相同区域的特征方向比较。该项损失权重为 0.1。所有学生都按人工标注学习画出变化区域，推理时只运行学生模型。</p>
<p class="small">图像以区域平均模拟分辨率下降，再用双线性插值恢复输入尺寸。所有条件使用相同的地理位置、标签和 0.5 判定阈值。</p>
<p class="small">感知帧（perception frame）来自 Change3D 的变化特征设计。高质量图对指导低质量图对的训练思路也见于 HiCD。<a href="https://arxiv.org/html/2503.18803v1">Change3D 原文</a> · <a href="https://arxiv.org/html/2401.10752v1">HiCD 原文</a></p></section></main>
<script>for(const b of document.querySelectorAll('button[data-target]')){b.onclick=()=>{for(const p of document.querySelectorAll('.case'))p.hidden=p.id!==b.dataset.target;for(const k of document.querySelectorAll('button[data-target]'))k.setAttribute('aria-pressed',String(k===b));};}</script></html>'''
    dst=HERE.parent.parent/"outputs"/"Change3D-跨分辨率训练对照.html"
    dst.write_text(html,encoding="utf8")
    print(dst)


if __name__=="__main__":
    main()
