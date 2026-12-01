"""Summarize paired Change3D predictions from the full LEVIR-CD validation split."""
import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
COUNT_KEYS = ("tn", "fp", "fn", "tp")
BOOT_SEED = 20261121
REPLICATES = 10000
METRICS = {"f1": "F1", "iou": "IoU", "precision": "精确率", "recall": "召回率", "fpr": "误报率"}
GROUPS = {"all": "全部图块", "changed": "含变化图块", "unchanged": "无变化图块"}


def read_pairs(path):
    pairs = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            shift = int(r["shift"])
            if shift not in (0, 4) or shift in pairs[r["tile"]]:
                raise ValueError(f"Duplicate or unexpected offset for {r['tile']}")
            if (int(r["dx"]), int(r["dy"])) not in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                raise ValueError(f"Invalid direction for {r['tile']}")
            counts = np.array([[int(r[k + suffix]) for k in COUNT_KEYS] for suffix in ("", "_full")])
            if (counts < 0).any() or tuple(counts.sum(axis=1)) != (224**2, 256**2):
                raise ValueError(f"Invalid confusion counts for {r['tile']}")
            if r["changed"] not in ("0", "1") or r["pilot"] not in ("0", "1"):
                raise ValueError(f"Invalid flags for {r['tile']}")
            if int(counts[1, 2:].sum() > 0) != int(r["changed"]):
                raise ValueError(f"Change flag inconsistent with full label for {r['tile']}")
            flags = (r["scene"], int(r["changed"]), int(r["pilot"]), int(r["dx"]), int(r["dy"]))
            pairs[r["tile"]][shift] = flags, counts
    tiles = []
    for name, levels in sorted(pairs.items()):
        if set(levels) != {0, 4}:
            raise ValueError(f"Incomplete pair for {name}")
        flags, orig = levels[0]
        other_flags, moved = levels[4]
        if flags != other_flags or not np.array_equal(orig[:, 2:].sum(1), moved[:, 2:].sum(1)):
            raise ValueError(f"Labels, directions, or scene IDs changed across offsets for {name}")
        tiles.append((flags, np.stack([orig, moved])))
    return tiles


def metric_values(c):
    tn, fp, fn, tp = np.moveaxis(c.astype(float), -1, 0)
    def rate(num, den):
        return np.divide(num * 100, den, out=np.full_like(den, np.nan), where=den > 0)
    return {
        "f1": rate(2*tp, 2*tp + fp + fn),
        "iou": rate(tp, tp + fp + fn),
        "precision": rate(tp, tp + fp),
        "recall": rate(tp, tp + fn),
        "fpr": rate(fp, fp + tn),
    }


def summarize_group(tiles, group):
    by_scene = defaultdict(lambda: np.zeros((2, 2, 4), dtype=np.int64))
    tile_count = 0
    for (scene, changed, *_), counts in tiles:
        if (group == "changed" and not changed) or (group == "unchanged" and changed):
            continue
        by_scene[scene] += counts
        tile_count += 1
    scene_counts = np.stack([by_scene[key] for key in sorted(by_scene)])
    totals = scene_counts.sum(axis=0)
    # Resample complete source scenes. A given draw uses the same scenes for both offsets.
    rng = np.random.default_rng(BOOT_SEED)
    n = len(scene_counts)
    weights = rng.multinomial(n, np.full(n, 1/n), size=REPLICATES)
    boot_counts = (weights @ scene_counts[:, :, 0, :].reshape(n, 8)).reshape(-1, 2, 4)
    exact, bootstrap = metric_values(totals[:, 0, :]), metric_values(boot_counts)
    metrics = {}
    for key in (("fpr",) if group == "unchanged" else ("f1", "iou", "precision", "recall")):
        clean, shifted = exact[key]
        deltas = bootstrap[key][:, 1] - bootstrap[key][:, 0]
        finite = deltas[np.isfinite(deltas)]
        if len(finite) < .99 * REPLICATES or not np.all(np.isfinite([clean, shifted])):
            raise ValueError(f"Too few valid paired draws in {group}: {key}")
        metrics[key] = dict(clean=float(clean), shifted=float(shifted), delta=float(shifted-clean),
                            ci95=np.percentile(finite, [2.5, 97.5]).tolist())
    all_pixels = metric_values(totals[:, 1, :])
    return dict(tiles=tile_count, scenes=n, metrics=metrics, counts_cropped=totals[:, 0, :].tolist(),
                counts_full=totals[:, 1, :].tolist(),
                full_tile_f1=all_pixels["f1"].tolist() if group != "unchanged" else None)


def summarize(tiles):
    out = {"bootstrap": {"seed": BOOT_SEED, "replicates": REPLICATES, "unit": "source scene"},
           "directions": dict(Counter(f"{flags[3]},{flags[4]}" for flags, _ in tiles))}
    for name, selected in (("all_tiles", tiles), ("excluding_pilot", [t for t in tiles if t[0][2] == 0])):
        out[name] = {group: summarize_group(selected, group) for group in GROUPS}
    return out


def fmt(value, digits=2, signed=False):
    if signed and abs(value) < 0.5*10**(-digits):
        return f"{0:.{digits}f}"
    return format(value, f"{'+' if signed else ''}.{digits}f").replace("-", "−")


def direction(value, digits=2):
    if abs(value) < 0.5 * 10**(-digits):
        return f"变化不足 {0.5 * 10**(-digits):g} 个百分点"
    return f"{'下降' if value < 0 else '上升'} {fmt(abs(value), digits)} 个百分点"


def render(stats, examples=""):
    main = stats["all_tiles"]
    follow = stats["excluding_pilot"]
    overall = main["all"]["metrics"]["f1"]
    changed = main["changed"]["metrics"]["f1"]
    negative = main["unchanged"]["metrics"]["fpr"]
    hold_f1 = follow["changed"]["metrics"]["f1"]
    original_tiles = main["all"]["tiles"]
    pilot_count = original_tiles - follow["all"]["tiles"]
    clean_pos, shifted_pos = main["changed"]["counts_cropped"]
    clean_neg, shifted_neg = main["unchanged"]["counts_cropped"]
    extra_pos_fp = shifted_pos[1]-clean_pos[1]
    extra_neg_fp = shifted_neg[1]-clean_neg[1]
    extra_fn = shifted_pos[2]-clean_pos[2]
    pure_border = stats.get("positive_only_in_margin", 0)
    rows = []
    for group, item in main.items():
        for j, (key, metric) in enumerate(item["metrics"].items()):
            digits = 3 if key == "fpr" else 2
            group_cell = (f'<th class="group" scope="rowgroup" rowspan="{len(item["metrics"])}">'
                          f'{GROUPS[group]}<small>{item["tiles"]:,} 个图块</small></th>') if j == 0 else ""
            low, high = metric["ci95"]
            rows.append(f'<tr>{group_cell}<th scope="row">{METRICS[key]}</th>'
                        f'<td>{fmt(metric["clean"], digits)}%</td><td>{fmt(metric["shifted"], digits)}%</td>'
                        f'<td>{fmt(metric["delta"], digits, True)}</td>'
                        f'<td>[{fmt(low, digits, True)}, {fmt(high, digits, True)}]</td></tr>')
    strong = changed["ci95"][1] < 0 and hold_f1["delta"] < 0
    decision = (
        "值得把“错位时仍能找准变化建筑”作为课程项目的问题。接下来可用同一训练集做两组等预算训练，"
        "只给实验组增加第二期图像的平移增强，再同时比较原图和错位图上的 F1。"
        if strong else
        "现有验证结果还不足以把训练收益作为租卡理由。先检查哪些场景贡献了分数变化，并验证更充分训练的基线模型。"
    )
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Change3D 在全部 LEVIR-CD 验证图块上的错位实验</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#faf9f6;color:#242e28;font:17px/1.75 "Microsoft YaHei",sans-serif}}
main{{max-width:960px;padding:clamp(22px,5vw,60px);margin:auto}}
h1,h2{{line-height:1.4}}h1{{font-size:clamp(26px,4vw,38px);margin:.25em 0 .55em}}h2{{margin:1.7em 0 .5em;font-size:23px}}
p{{margin:.55em 0}}small{{display:block;font-weight:400;color:#496354}}.lead{{font-size:19px}}
.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;background:#fff;min-width:610px;font-variant-numeric:tabular-nums}}
th,td{{padding:.48em .68em;border-bottom:1px solid #d6ded6;text-align:right;white-space:nowrap}}
thead th{{background:#244439;color:white;text-align:right}}th.group,th[scope=row],thead th:nth-child(-n+2){{text-align:left}}
.group{{vertical-align:top;background:#f0f4ee}}.note{{font-size:15px;color:#45594d}}li{{margin:.35em 0}}
</style></head><body><main><h1>两张航拍图错开 4 像素，Change3D 还能找准变化的建筑吗？</h1>
<p class="lead">在 LEVIR-CD 全部 {original_tiles:,} 个验证图块上，只移动第二期图像后，F1 从
<strong>{fmt(overall['clean'])}%</strong> 变为 <strong>{fmt(overall['shifted'])}%</strong>，
{direction(overall['delta'])}。含建筑变化的图块上，F1 {direction(changed['delta'])}；
无变化图块上，误报率{direction(negative['delta'],3)}。</p>
<h2>原图和错位图的逐项比较</h2>
<p>每个图块在两种条件下使用同一张标注、同一块评分区域。先合并像素计数，再算各项指标。</p>
<div class="scroll"><table><thead><tr><th>样本</th><th>指标</th><th>原图</th><th>偏移 4 像素</th><th>差值¹</th><th>差值的 95% 区间¹</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<p class="note">¹ 错位图减原图，单位为百分点。同一原始场景可以切出多个图块。区间按原始场景成对重采样 10,000 次计算，用来描述换一批相似场景时结果可能有多大波动。</p>
<p><strong>怎么看这些数字？</strong> 精确率（precision）问“模型圈出来的变化像素里，有多少圈对了”，召回率（recall）问“实际变化的像素里，有多少被找到了”。F1 综合两者。IoU（交并比）衡量预测区域和标注区域重合到什么程度。对整张都无变化的图，更直观的是误报率（false positive rate），也就是被误标为变化的像素占比。</p>
<p>在含变化图块里，偏移后比原图多出 {extra_pos_fp:,} 个误报像素、{extra_fn:,} 个漏检像素。在无变化图块里，误报像素净增加 {extra_neg_fp:,} 个。这里数的是像素，同一栋楼可能占很多像素。</p>
<h2>去掉预实验图块，结论如何？</h2>
<p>从本次验证中剔除预实验见过的 {pilot_count} 个图块后，还剩 {follow['all']['tiles']:,} 个。其中 {follow['changed']['tiles']} 个含变化图块的 F1 从
{fmt(hold_f1['clean'])}% 变为 {fmt(hold_f1['shifted'])}%，{direction(hold_f1['delta'])}（95% 区间 [{fmt(hold_f1['ci95'][0],2,True)}, {fmt(hold_f1['ci95'][1],2,True)}] 个百分点）。
剩余 {follow['unchanged']['tiles']} 个无变化图块的误报率{direction(follow['unchanged']['metrics']['fpr']['delta'],3)}。
这里剔除的是图块；相邻图块仍可能来自同一处场景。</p>
<h2>对项目选题意味着什么？</h2><p>{decision}</p>
{examples}
<h2>实验设置</h2><ul>
<li>运行本地训练了 1,000 步的 Change3D 基线权重。只读 LEVIR-CD 验证集，覆盖 {main['all']['scenes']} 个原始场景，通过 CPU 计算。</li>
<li>对于同一张 256 × 256 图块，保持第一期图像和标注不动，把第二期图像沿所分配的水平或垂直方向平移 4 像素，使用镜像填边。每个图块测试一个方向，每个原始场景的 16 个图块中，上下左右四个方向各占 4 个。预实验用过的图块沿用原方向。</li>
<li>阈值固定为 0.5。两种条件都裁去每边 16 像素，对中间的 224 × 224 区域计分。分组依据整张图的原始标注，其中 {pure_border} 个含变化图块的变化标签完全落在裁去的边缘内。作为核对，在完整 256 × 256 图块上重算原图总体 F1 为 {fmt(main['all']['full_tile_f1'][0],4)}%，训练记录为 77.7969%。</li>
<li>本次测量针对这个训练检查点和人工整像素平移。自然影像中的局部变形、更充分训练的模型及增强训练的实际收益还要另行评估。</li>
</ul></main></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=Path, default=ROOT/"work/full_shift/counts.csv")
    parser.add_argument("--json", type=Path, default=ROOT/"work/full_shift/summary.json")
    parser.add_argument("--html", type=Path, default=ROOT/"outputs/Change3D-全验证集错位实验.html")
    parser.add_argument("--examples", type=Path, default=ROOT/"work/full_shift/examples.html")
    args = parser.parse_args()
    tiles = read_pairs(args.counts)
    if len(tiles) != 1024:
        raise ValueError(f"Expected 1,024 validation tiles, found {len(tiles)}")
    stats = summarize(tiles)
    stats["positive_only_in_margin"] = sum(bool(flags[1]) and int(counts[0,0,2:].sum())==0 for flags,counts in tiles)
    for path in (args.json, args.html):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(stats, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    examples = args.examples.read_text(encoding="utf-8") if args.examples.is_file() else ""
    args.html.write_text(render(stats, examples), encoding="utf-8")


if __name__ == "__main__":
    main()
