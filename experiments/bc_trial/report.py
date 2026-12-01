"""Summarize the matched fixed-final-checkpoint validation results with paired scene resampling."""
import argparse
import base64
from io import BytesIO
import json
import os
from pathlib import Path

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
import numpy as np
from evaluate import CONFUSION, EXAMPLES, FULL, HERE, MARGIN, RUN, mask_path, plan_from_counts, sha256, validation_rows, write_json

BOOTSTRAPS = 10000
BOOT_SEED = 20261123
METRICS = {"f1":"F1","iou":"IoU","precision":"精确率","recall":"召回率","fpr":"误报率"}
TITLE = {"all":"全部验证图块","changed":"含建筑变化图块","unchanged":"无建筑变化图块"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def gradient_ratios(rows):
    ratios=np.array([100*r["gradient_ratio"] for r in rows
                     if r["gradient_ratio"] is not None and np.isfinite(r["gradient_ratio"])])
    out={"steps":len(rows),"valid_ratios":len(ratios)}
    if len(ratios):
        q25,med,q75=np.percentile(ratios,[25,50,75])
        out.update(q25_percent=float(q25),median_percent=float(med),q75_percent=float(q75))
    return out


def load_counts(run, prior):
    schedule = read_json(run/"training_protocol.json")
    plan = plan_from_counts(prior)
    scenes = sorted(plan)
    scene_index = {scene:i for i, scene in enumerate(scenes)}
    arrays = np.zeros((2,len(scenes),2,2,4), dtype=np.int64)  # changed flag, scene, arm, offset, TN/FP/FN/TP
    manifests = {}
    examples = {}
    for ai,arm in enumerate(("B","C")):
        folder=run/arm
        done=read_json(folder/"complete.json")
        protocol=read_json(folder/"eval_protocol.json")
        if (done["arm"]!=arm or done["steps"]!=schedule["steps"] or done["initial_sha256"]!=schedule["checkpoint_sha256"]
                or done["schedule_sha256"]!=schedule["schedule_sha256"] or protocol["arm"]!=arm
                or protocol["origin_sha256"]!=done["initial_sha256"] or protocol["geometry_sha256"]!=sha256(prior)
                or protocol["weight_sha256"]!=sha256(folder/done["final"])):
            raise ValueError(f"{arm} training and validation manifests disagree")
        manifests[arm] = protocol
        for r in validation_rows(folder/"validation.csv",plan):
            loc = (int(r["changed"]),scene_index[r["scene"]],ai,int(r["shift"])//4)
            counts = [int(r[c]) for c in CONFUSION]
            arrays[loc]+=np.array(counts)
            if r["tile"] in EXAMPLES:
                case=examples.setdefault(r["tile"],{"dx_unit":int(r["dx"]),"dy_unit":int(r["dy"]),"counts":{}})
                case["counts"].setdefault(arm,{})[r["shift"]]=counts
    for key in ("geometry_sha256","origin_sha256","protocol_sha256","device","architecture_sha256","threshold","margin","offsets","split","version","torch_version"):
        if manifests["B"][key]!=manifests["C"][key]:
            raise ValueError(f"Unmatched evaluation setting: {key}")
    return arrays, plan, schedule, manifests, examples


def scores(counts):
    tn,fp,fn,tp = np.moveaxis(counts.astype(float),-1,0)
    def pct(n,d):
        return np.divide(100*n,d,out=np.full_like(d,np.nan),where=d>0)
    return {"f1":pct(2*tp,2*tp+fp+fn), "iou":pct(tp,tp+fp+fn),
            "precision":pct(tp,tp+fp), "recall":pct(tp,tp+fn), "fpr":pct(fp,fp+tn)}


def compare(arr, keys, ntiles):
    # Draw whole scenes once. B, C and both offsets use the same draw.
    arr=arr[arr.sum(axis=(1,2,3))>0]
    n=len(arr)
    weights=np.random.default_rng(BOOT_SEED).multinomial(n,np.full(n,1/n),size=BOOTSTRAPS)
    boot=scores((weights @ arr.reshape(n,-1)).reshape(-1,2,2,4))
    summed=arr.sum(axis=0)
    original=scores(summed)
    result={"tiles":ntiles,"scenes":n,"counts":summed.tolist(),"metrics":{}}
    for k in keys:
        vals=original[k]
        if not np.isfinite(vals).all():
            raise ValueError(f"Undefined full-group metric: {k}")
        item={}
        for offset,label in enumerate(("clean","shift4")):
            delta_boot=boot[k][:,1,offset]-boot[k][:,0,offset]
            valid=delta_boot[np.isfinite(delta_boot)]
            if len(valid)<.99*BOOTSTRAPS:
                raise ValueError(f"Unstable bootstrap denominator: {k} {label}")
            item[label]={"B":float(vals[0,offset]),"C":float(vals[1,offset]),
                         "C_minus_B_pp":float(vals[1,offset]-vals[0,offset]),
                         "paired_scene_ci95_pp":np.percentile(valid,[2.5,97.5]).tolist()}
        item["shift_minus_clean_pp"]={arm:float(vals[i,1]-vals[i,0]) for i,arm in enumerate(("B","C"))}
        paired_gain=boot[k][:,1,:]-boot[k][:,0,:]
        interaction=paired_gain[:,1]-paired_gain[:,0]
        finite=interaction[np.isfinite(interaction)]
        item["additional_gain_under_shift"]={
            "point_pp":item["shift4"]["C_minus_B_pp"]-item["clean"]["C_minus_B_pp"],
            "paired_scene_ci95_pp":np.percentile(finite,[2.5,97.5]).tolist()}
        result["metrics"][k]=item
    return result


def decision(original, shifted):
    dlo,dhi=shifted["paired_scene_ci95_pp"]
    if dlo>0:
        evidence="在这批错位图上，按场景估计的 F1 差值区间整体高于零。"
    elif dhi<0:
        evidence="在这批错位图上，按场景估计的 F1 差值区间整体低于零。"
    else:
        evidence="错位图的 F1 差值区间包含零，当前单次训练对照尚未显示稳定的收益。"
    clean_word="提高" if original["C_minus_B_pp"]>=0 else "降低"
    return (f"加入感知特征指导后，错位图上的 F1 差值为 {shifted['C_minus_B_pp']:+.2f} 个百分点。"
            f"{evidence}原图 F1 同时{clean_word}了 {abs(original['C_minus_B_pp']):.2f} 个百分点。")


def visual_cases(stats, run, data):
    from PIL import Image
    def embedded(arr, text):
        stream=BytesIO()
        Image.fromarray(arr).save(stream,format="PNG")
        uri="data:image/png;base64,"+base64.b64encode(stream.getvalue()).decode("ascii")
        return f'<figure><img src="{uri}" loading="lazy" alt="{text}"><figcaption>{text}</figcaption></figure>'
    chunks=[]
    for tile, description in EXAMPLES.items():
        c=stats["examples"][tile]
        with Image.open(data/"t1"/tile) as im:
            rgb=np.array(im.convert("RGB"))[MARGIN:-MARGIN,MARGIN:-MARGIN]
        with Image.open(data/"label"/tile) as im:
            gt=np.array(im.convert("L"))[MARGIN:-MARGIN,MARGIN:-MARGIN]>0
        panels=[embedded(rgb,"第一期原图"),embedded(gt.astype(np.uint8)*255,"人工标注 · 白色为变化")]
        for shift in (0,4):
            for arm in ("B","C"):
                with Image.open(mask_path(run/arm,tile,shift)) as im:
                    pred=np.array(im)>0
                expected=c["counts"][arm][str(shift)]
                if pred.shape != gt.shape or np.bincount((gt*2+pred).ravel(),minlength=4).tolist()!=expected:
                    raise ValueError(f"Example mask disagrees with measured counts: {tile}/{arm}/{shift}")
                composite=(rgb*.52).astype(np.uint8)
                composite[pred & gt]=[61,185,117]
                composite[pred & ~gt]=[251,138,52]
                composite[~pred & gt]=[79,163,249]
                tag="原图" if shift==0 else "错位 4 像素"
                panels.append(embedded(composite,f"{arm} · {tag}"))
        b,c4=c["counts"]["B"]["4"],c["counts"]["C"]["4"]
        chunks.append(f'<h3>{description}</h3><p><code>{tile}</code>，'
                      f'向量（{4*c["dx_unit"]:+d}, {4*c["dy_unit"]:+d}）像素。错位时，B 有 {b[1]} 个误报、{b[2]} 个漏检像素，'
                      f'C 有 {c4[1]} 个误报、{c4[2]} 个漏检像素。</p><div class="cases">{"".join(panels)}</div>')
    return ''.join(chunks)


def render(stats, case_html):
    group_tables=[]
    for group,entry in stats["groups"].items():
        items=[]
        for key,metric in entry["metrics"].items():
            p=4 if key=="fpr" else 2
            for index,label in enumerate(("clean","shift4")):
                row=metric[label]
                lo,hi=row["paired_scene_ci95_pp"]
                items.append(f'<tr><th>{METRICS[key]}</th><td>{"原图" if index==0 else "偏移 4 像素"}</td>'
                             f'<td>{row["B"]:.{p}f}%</td><td>{row["C"]:.{p}f}%</td>'
                             f'<td>{row["C_minus_B_pp"]:+.{p}f}</td><td>[{lo:+.{p}f}, {hi:+.{p}f}]</td></tr>')
        group_tables.append(f'<h2>{TITLE[group]}</h2><p>{entry["tiles"]:,} 对图块，来自 {entry["scenes"]} 个原始场景。</p>'
                            '<div class="scroll"><table><thead><tr><th>指标</th><th>输入</th><th>B 仅错位增强</th><th>C 加特征指导</th><th>C−B（百分点）</th><th>95% 场景区间</th></tr></thead><tbody>'
                            +''.join(items)+'</tbody></table></div>')
    grad=stats["gradient_probe"]
    interaction=stats["groups"]["all"]["metrics"]["f1"]["additional_gain_under_shift"]
    lo,hi=interaction["paired_scene_ci95_pp"]
    protocol=stats["training"]
    extra=f'<p>C 组前 {grad["steps"]} 步中有 {grad["valid_ratios"]} 次可比较。第二阶段增强层中，额外指导项梯度相当于原任务梯度的中位数为 <b>{grad["median_percent"]:.3f}%</b>，四分位范围为 {grad["q25_percent"]:.3f}% 至 {grad["q75_percent"]:.3f}%。梯度大小描述该层收到的训练信号，最终检测效果见上表。</p>' if grad["valid_ratios"] else "<p>前几步未取得有效梯度比例。</p>"
    grad_rows=[]
    for key,title in (("changed","评分区含变化"),("unchanged","评分区无变化")):
        g=grad["by_scored_label"][key]
        number=f'{g["median_percent"]:.3f}%' if g["valid_ratios"] else "无可用比例"
        grad_rows.append(f'<tr><td>{title}</td><td>{g["valid_ratios"]}/{g["steps"]}</td><td>{number}</td></tr>')
    extra+='<div class="scroll"><table><tr><th>训练样本</th><th>可计算比例数 / 抽查步数</th><th>中位梯度比例</th></tr>'+''.join(grad_rows)+'</table></div><p>当原任务梯度接近零时，相除后的比例容易变大。解读时同时参考样本是否含变化、分组样本量和最终验证分数。</p>'
    text=stats["decision"]
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Change3D 感知帧短训对照</title><style>*{{box-sizing:border-box}}body{{max-width:1080px;margin:auto;padding:28px 4vw 64px;background:#faf9f6;color:#21382d;font:17px/1.75 'Microsoft YaHei',sans-serif}}h1,h2{{line-height:1.4}}h2{{margin-top:1.65em}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;min-width:720px}}td,th{{text-align:left;padding:.36em .5em;border-bottom:1px solid #cbd5cd}}thead{{background:#e5eee8}}.cases{{display:grid;gap:.6em;grid-template-columns:repeat(6,1fr)}}figure{{margin:0;min-width:0}}figure img{{width:100%;display:block}}figcaption{{font-size:14px}}@media(max-width:750px){{.cases{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}</style></head>
<body><main><h1>同样练习错位图，额外指导感知帧有多少收益？</h1><p><strong>{text}</strong></p>
<p>两组从同一份本地已训练 1,000 步的 Change3D 权重出发，各续训 {protocol["steps"]:,} 步，用相同图块、随机种子、位移和优化器。B 组在原图和轻微错位图上接受建筑变化标注监督。C 组额外要求错位图的第二阶段感知特征接近同一位置的原图特征，原图特征作为固定参考。两个模型推理时均只接收一对图像。</p>
{''.join(group_tables)}
<h2>三个事先选定的验证图块</h2><p>沿用先导报告的三个图块，选择时尚未获得 B/C 训练结果。预先选择的案例用来观察具体错误，整体效果以上面的全验证集指标判断。四幅预测图统一叠在第一期影像上，绿色表示正确检出的变化，橙色为误报，蓝色为漏检。</p>{case_html}
<h2>训练信号</h2>{extra}
<h2>错位时是否有额外改善？</h2><p>把错位图上的 C−B 减去正常图上的 C−B，F1 的差为 {interaction["point_pp"]:+.3f} 个百分点，场景配对 95% 区间为 [{lo:+.3f}, {hi:+.3f}]。正值表示 C 相对 B 的优势在错位时更大（或劣势更小）。应结合两种条件各自的实际 F1 来判断是否值得采用。</p>
<h2>如何理解这次对照</h2><p>评分使用 LEVIR-CD 验证集的 1,024 个图块，所有分数先合并像素计数再计算。每个图块使用既定的水平或垂直方向，并固定第一期图像和标注，只移动第二期。两个模型及两种输入全部裁去四边各 16 像素，在同一 224×224 区域以 0.5 为阈值。F1 综合误报和漏检，IoU 衡量预测变化区域与标注区域的重叠程度，误报率表示标为无变化的像素中有多少被误判。图块是否含变化按整幅 256×256 标注判定。</p>
<p>C−B 表示在相同输入上 C 相对 B 的变化。95% 区间按原始场景配对重采样 {BOOTSTRAPS:,} 次计算。每一组训练只使用一个种子，这些区间反映场景抽样波动，跨训练种子的波动有待另行测量。本次比较使用固定步数的最终权重与验证集，原论文测试成绩使用不同的训练预算与评分条件。</p>
<h2>已有研究及本实验的位置</h2><p>TRSR-Net 在测试时只移动第二期影像，第一期和标注固定，水平、垂直方向同时偏移 2、4 或 8 个像素。作者报告了性能随错位程度的变化。我们的诊断沿单一方向平移，并单独比较错位训练时指导感知帧是否带来收益。<a href="https://link.springer.com/article/10.1007/s44443-026-01358-2">TRSR-Net 第 3.7 节</a></p>
<p>BSCNet 在 LEVIR-CD 的 5% 标注设置下，同步变换两期图像以保持配准。在最终预测一致性基础上增加中间边缘特征一致性后，F1 从 88.04% 提高到 88.42%。这为指导建筑变化检测模型的中间特征提供了先例。把这种思路用于只有第二期发生平移的 Change3D 感知帧，其收益需要当前的 B、C 配对对照来衡量。<a href="https://www.mdpi.com/2073-8994/18/9/1428#tbl7-symmetry-18-01428">BSCNet 第 4.4.2 节与表 7</a></p></main></body></html>"""


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=RUN)
    parser.add_argument("--prior-counts",type=Path,default=FULL/"counts.csv")
    parser.add_argument("--dataset",type=Path,help="LEVIR-CD root containing val/ (for case images)")
    parser.add_argument("--html",type=Path,default=HERE.parents[1]/"outputs"/"Change3D-感知帧短训对照.html")
    args=parser.parse_args()
    arrays, plan, training, manifests, examples=load_counts(args.run,args.prior_counts)
    changed=sum(info[0] for g in plan.values() for info in g.values())
    keys=("f1","iou","precision","recall")
    groups={"all":compare(arrays.sum(axis=0),keys,1024),"changed":compare(arrays[1],keys,changed),
            "unchanged":compare(arrays[0],("fpr",),1024-changed)}
    history=read_json(args.run/"C"/"history.json")
    probes=[r for r in history if "gradient_ratio" in r]
    gradient=gradient_ratios(probes)
    gradient["by_scored_label"]={"changed":gradient_ratios([r for r in probes if r["changed_pixels_scored"]>0]),
                                 "unchanged":gradient_ratios([r for r in probes if r["changed_pixels_scored"]==0])}
    overall=groups["all"]["metrics"]["f1"]
    summary=dict(groups=groups, training=training, validation=manifests, gradient_probe=gradient,examples=examples,
                 bootstrap={"unit":"paired original scene","seed":BOOT_SEED,"draws":BOOTSTRAPS},
                 count_axis_order=["arm (B,C)","condition (clean,shift4)","TN,FP,FN,TP"],
                 decision=decision(overall["clean"],overall["shift4"]))
    case_html=visual_cases(summary,args.run,Path(args.dataset or training["dataset"])/"val")
    write_json(args.run/"summary.json",summary)
    args.html.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.html.with_name(f".{args.html.name}.{os.getpid()}.tmp")
    tmp.write_text(render(summary,case_html),encoding="utf8")
    tmp.replace(args.html)
    print(f"Paired contrast (percentage points): clean={overall['clean']['C_minus_B_pp']:+.4f}; shift={overall['shift4']['C_minus_B_pp']:+.4f}")
    print(f"Report: {args.html}")


if __name__=="__main__":
    main()
