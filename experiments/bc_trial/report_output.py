"""Report the fixed-budget B/C/D experiment, reusing saved validation counts and masks."""
import argparse
import base64
from html import escape
from io import BytesIO
import os
from pathlib import Path

from report import (BOOT_SEED, BOOTSTRAPS, METRICS, TITLE, gradient_ratios,
                    load_counts, read_json, scores)
import numpy as np
from PIL import Image

from evaluate import (CONFUSION, EXAMPLES, FULL, HERE, MARGIN, RUN, mask_path,
                      sha256, validation_rows, write_json)

ARMS = ("B", "C", "D")
CONDITIONS = ("clean", "shift4")
INPUT_NAMES = {"clean": "原图", "shift4": "错位 4 像素"}
CONTRASTS = (("C", "D"), ("D", "B"), ("C", "B"))
MAIN = "C_minus_D"
AUX = "D_minus_B"


def load_trial(run, prior):
    counts_bc, plan, training, manifests, cases = load_counts(run, prior)
    folder = run / "D"
    done = read_json(folder / "complete.json")
    protocol = read_json(folder / "eval_protocol.json")
    if (done["arm"] != "D" or protocol["arm"] != "D" or done["steps"] != training["steps"]
            or done["initial_sha256"] != training["checkpoint_sha256"]
            or done["schedule_sha256"] != training["schedule_sha256"]
            or protocol["weight_sha256"] != sha256(folder / done["final"])):
        raise ValueError("D training and validation manifests disagree")
    for arm, previous in manifests.items():
        for key in previous.keys() - {"arm", "weight_sha256"}:
            if previous[key] != protocol[key]:
                raise ValueError(f"Unmatched evaluation setting {key} between {arm} and D")
    manifests["D"] = protocol
    ordered_scenes = {s: i for i, s in enumerate(sorted(plan))}
    counts_d = np.zeros_like(counts_bc[:, :, :1])
    for row in validation_rows(folder / "validation.csv", plan):
        counts = [int(row[k]) for k in CONFUSION]
        counts_d[int(row["changed"]), ordered_scenes[row["scene"]], 0, int(row["shift"]) // 4] += counts
        if row["tile"] in EXAMPLES:
            cases[row["tile"]]["counts"].setdefault("D", {})[row["shift"]] = counts
    calibration = read_json(folder / "calibration.json")
    summary = calibration["summary"]
    if (done["output_weight"] != calibration["output_weight"] or summary["n"] != training["gradient_probe_steps"]
            or not np.isfinite(calibration["output_weight"]) or calibration["output_weight"] <= 0):
        raise ValueError("D calibration is inconsistent with the recorded final training run")
    return np.concatenate([counts_bc, counts_d], axis=2), plan, training, manifests, cases, calibration


def interval(samples):
    valid = samples[np.isfinite(samples)]
    if len(valid) < .99 * BOOTSTRAPS:
        raise ValueError("Too many undefined paired bootstrap statistics")
    return np.percentile(valid, [2.5, 97.5]).tolist()


def group_results(scene_counts, keys, tile_count):
    # Each bootstrap draw uses identical scenes for all three arms and both conditions.
    active = scene_counts[scene_counts.sum(axis=(1, 2, 3)) > 0]
    n = len(active)
    rng = np.random.default_rng(BOOT_SEED)
    frequencies = rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAPS)
    boot_counts = (frequencies @ active.reshape(n, -1)).reshape(BOOTSTRAPS, 3, 2, 4)
    totals = active.sum(axis=0)
    observed, boot = scores(totals), scores(boot_counts)
    metrics = {}
    for key in keys:
        values = observed[key]
        if not np.isfinite(values).all():
            raise ValueError(f"Undefined observed score for {key}")
        levels = {arm: dict(zip(CONDITIONS, values[i].tolist())) for i, arm in enumerate(ARMS)}
        contrasts = {}
        for first, second in CONTRASTS:
            i, j = ARMS.index(first), ARMS.index(second)
            diff = values[i] - values[j]
            draws = boot[key][:, i] - boot[key][:, j]
            result = {condition: {"point_pp": float(diff[z]), "ci95_pp": interval(draws[:, z])}
                      for z, condition in enumerate(CONDITIONS)}
            result["shift_minus_clean"] = {"point_pp": float(diff[1] - diff[0]),
                                          "ci95_pp": interval(draws[:, 1] - draws[:, 0])}
            contrasts[f"{first}_minus_{second}"] = result
        metrics[key] = {"score_percent": levels, "contrasts": contrasts}
    return {"tiles": tile_count, "scenes": n, "counts": totals.tolist(), "metrics": metrics}


def actual_probes(run, training):
    schedule = read_json(run / "schedule.json")
    gradients = {}
    for arm in ("C", "D"):
        rows = read_json(run / arm / "history.json")
        if len(rows) != training["steps"]:
            raise ValueError(f"{arm} history has {len(rows)} steps")
        for i, row in enumerate(rows):
            if row["step"] != i + 1 or any(row[k] != schedule[i][k] for k in ("tile", "dx", "dy")):
                raise ValueError(f"{arm} schedule mismatch at step {i + 1}")
        checked = rows[:training["gradient_probe_steps"]]
        for row in checked:
            norm, extra, ratio = (row[k] for k in ("supervised_gradient_norm", "extra_gradient_norm", "gradient_ratio"))
            if (not np.isfinite([norm, extra]).all() or min(norm, extra) < 0 or
                    (norm > 0 and (ratio is None or not np.isclose(ratio, extra / norm))) or
                    (norm == 0 and ratio is not None)):
                raise ValueError(f"Invalid {arm} gradient probe at step {row['step']}")
        gradients[arm] = {"all": gradient_ratios(checked),
                          "changed": gradient_ratios([r for r in checked if r["changed_pixels_scored"] > 0]),
                          "unchanged": gradient_ratios([r for r in checked if r["changed_pixels_scored"] == 0])}
    return gradients


def format_effect(entry, digits=2):
    lo, hi = entry["ci95_pp"]
    return f'{entry["point_pp"]:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]'


def explain_effect(effect, positive, negative, uncertain):
    lower, upper = effect["ci95_pp"]
    if lower > 0:
        return positive
    if upper < 0:
        return negative
    return uncertain


def interpretation(stats):
    f1 = stats["groups"]["all"]["metrics"]["f1"]["contrasts"]
    main, aux = f1[MAIN], f1[AUX]
    shifted = explain_effect(main["shift4"], "错位图上的 F1 支持感知帧指导。", "错位图上的 F1 支持输出指导。",
                             "错位图上的 F1 差值区间包含零，这批场景还无法区分两种指导。")
    interaction = explain_effect(main["shift_minus_clean"], "C 相对 D 的表现，在错位图上比在原图上更好。",
                                 "C 相对 D 的表现，在错位图上比在原图上更差。",
                                 "数据还无法区分两种指导对错位的敏感性。")
    reference = explain_effect(aux["shift4"], "相对只做错位增强，输出指导在错位图上提高了 F1。",
                               "相对只做错位增强，输出指导在错位图上降低了 F1。",
                               "输出指导与只做错位增强在错位图上的 F1 差值区间包含零。")
    return (f'错位 4 像素时，C−D 的 F1 差值为 {format_effect(main["shift4"], 3)} 个百分点。{shifted}'
            f'在对齐的原图上，C−D 为 {format_effect(main["clean"])} 个百分点。'
            f'两者相减为 {format_effect(main["shift_minus_clean"], 3)} 个百分点。{interaction}'
            f'辅助对照中，错位时 D−B 为 {format_effect(aux["shift4"])} 个百分点。{reference}')


def figure(pixels, caption):
    png = BytesIO()
    Image.fromarray(pixels).save(png, format="PNG")
    uri = base64.b64encode(png.getvalue()).decode("ascii")
    return f'<figure><img src="data:image/png;base64,{uri}" loading="lazy" alt="{caption}"><figcaption>{caption}</figcaption></figure>'


def case_cards(summary, run, val):
    cards = []
    for tile, title in EXAMPLES.items():
        sample = summary["examples"][tile]
        crop = np.s_[MARGIN:-MARGIN, MARGIN:-MARGIN]
        with Image.open(val / "t1" / tile) as image:
            first = np.array(image.convert("RGB"))[crop]
        with Image.open(val / "t2" / tile) as image:
            second = np.array(image.convert("RGB"))
        dx, dy = 4 * sample["dx_unit"], 4 * sample["dy_unit"]
        h, w = second.shape[:2]
        moved = second[MARGIN-dy:h-MARGIN-dy, MARGIN-dx:w-MARGIN-dx]
        with Image.open(val / "label" / tile) as image:
            gt = np.array(image.convert("L"))[crop] > 0
        panels = [figure(first, "第一期原图"), figure(second[crop], "第二期原图"),
                  figure(moved, "第二期平移 4 像素后"), figure(gt.astype(np.uint8) * 255, "人工标注，白色为变化")]
        for shift, name in zip((0, 4), INPUT_NAMES.values()):
            for arm in ("C", "D"):
                with Image.open(mask_path(run / arm, tile, shift)) as image:
                    pred = np.array(image.convert("L")) > 0
                if (pred.shape != gt.shape or
                        np.bincount((gt * 2 + pred).ravel(), minlength=4).tolist() != sample["counts"][arm][str(shift)]):
                    raise ValueError(f"Saved mask differs from validation counts for {arm}/{tile}/{shift}")
                overlay = (first * .52).astype(np.uint8)
                overlay[pred & gt] = [61, 185, 117]
                overlay[pred & ~gt] = [251, 138, 52]
                overlay[~pred & gt] = [79, 163, 249]
                panels.append(figure(overlay, f"{arm} · {name}"))
        c, d = (sample["counts"][arm]["4"] for arm in ("C", "D"))
        cards.append(f'<article><h3>{title}</h3><p><code>{tile}</code>，第二期平移量为'
                     f'（{sample["dx_unit"] * 4:+d}, {sample["dy_unit"] * 4:+d}）像素。错位时，'
                     f'C 有 {c[1]} 个误报像素和 {c[2]} 个漏检像素，D 有 {d[1]} 个误报像素和 {d[2]} 个漏检像素。</p>'
                     f'<div class="predictions">{"".join(panels[:4])}</div><div class="predictions">{"".join(panels[4:])}</div></article>')
    return "".join(cards)


def tables(stats):
    parts = []
    for group, entry in stats["groups"].items():
        rows = []
        for key, metric in entry["metrics"].items():
            digits = 4 if key == "fpr" else 2
            for name in CONDITIONS:
                levels = "".join(f'<td>{metric["score_percent"][arm][name]:.{digits}f}%</td>' for arm in ARMS)
                diffs = "".join(f'<td>{format_effect(metric["contrasts"][label][name], digits)}</td>' for label in (MAIN, AUX))
                rows.append(f'<tr><th>{METRICS[key]}</th><td>{INPUT_NAMES[name]}</td>{levels}{diffs}</tr>')
        parts.append(f'<h3>{TITLE[group]}</h3><p>{entry["tiles"]:,} 对图块，来自 {entry["scenes"]} 个场景。</p>'
                     '<div class="scroll"><table><thead><tr><th>指标</th><th>输入</th><th>B</th><th>C</th><th>D</th>'
                     '<th>C−D [95% 区间]</th><th>D−B [95% 区间]</th></tr></thead><tbody>'
                     + "".join(rows) + '</tbody></table></div>')
    return "".join(parts)


def gradient_table(stats):
    rows = []
    for group, title in (("all", "全部训练图块"), ("changed", "评分区含变化"), ("unchanged", "评分区无变化")):
        for arm in ("C", "D"):
            g = stats["actual_train_gradient_ratio"][arm][group]
            if g["valid_ratios"]:
                ratio = f'{g["median_percent"]:.3f}%（{g["q25_percent"]:.3f}% 至 {g["q75_percent"]:.3f}%）'
            else:
                ratio = "无可计算比例"
            rows.append(f'<tr><th>{title}</th><td>{arm}</td><td>{g["valid_ratios"]}/{g["steps"]}</td><td>{ratio}</td></tr>')
    return ('<div class="scroll"><table><thead><tr><th>训练图块</th><th>组别</th><th>可计算 / 抽查步数</th>'
            '<th>中位数（第 25 至 75 百分位）</th></tr></thead><tbody>' + "".join(rows) + '</tbody></table></div>')


def render(stats, cases):
    cal, training = stats["calibration"], stats["training"]
    metrics = stats["groups"]["all"]["metrics"]
    f1 = metrics["f1"]["score_percent"]
    drops = "、".join(f'{arm} 组 {f1[arm]["clean"] - f1[arm]["shift4"]:.2f}' for arm in ARMS)
    feature_baseline = metrics["f1"]["contrasts"]["C_minus_B"]["shift_minus_clean"]
    rows = []
    for key in ("f1", "iou"):
        item = metrics[key]
        for label, display in ((MAIN, "C−D"), (AUX, "D−B")):
            values = "".join(f'<td>{format_effect(item["contrasts"][label][cond], 3)}</td>'
                             for cond in (*CONDITIONS, "shift_minus_clean"))
            rows.append(f'<tr><th>{METRICS[key]}</th><td>{display}</td>{values}</tr>')
    return f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Change3D · 输出指导与感知帧指导</title><style>*{{box-sizing:border-box}}body{{max-width:1000px;margin:auto;padding:30px 4vw 64px;color:#18382f;background:#f8faf7;font:16px/1.7 "Microsoft YaHei",sans-serif}}h1,h2,h3{{line-height:1.4}}h1{{font-size:clamp(1.9rem,4vw,2.7rem)}}h2{{margin-top:2em}}article{{padding:10px 0 22px;border-top:1px solid #c5d3ca}}.lead{{background:#e5efe7;padding:16px 20px;border-left:4px solid #337a5c}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}td,th{{text-align:left;padding:.45em .55em;border-bottom:1px solid #cbd7cd;white-space:nowrap}}thead{{background:#e8eee8}}.pictures,.predictions{{display:grid;gap:10px;margin:.7em 0}}.pictures{{grid-template-columns:repeat(3,minmax(0,1fr));max-width:670px}}.predictions{{grid-template-columns:repeat(4,minmax(0,1fr))}}figure{{margin:0}}img{{width:100%;display:block}}figcaption{{font-size:.88rem}}@media(max-width:650px){{.predictions{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}</style></head>
<body><main><h1>两张航拍图错位时，指导模型的哪一步更有效？</h1>
<p>目标是圈出两期航拍图里新建或拆除的建筑。若把第二期影像挪动几格，原地未动的屋顶也会出现错开的边缘。三组都练习在这种情况下找变化，差别在于模型接受哪一种额外提示。</p>
<ul><li><b>B · 只做错位增强。</b>将原图和轻微错位图分别送入模型，都用同一张人工变化标注评分。</li>
<li><b>C · 感知帧指导（feature consistency）。</b>Change3D 处理两期照片时，会更新一张记录变化线索的内部特征图。C 取第二阶段增强后的感知帧，让错位图和原图在同一位置提取到相似的线索。辅助项权重为 {training["weight_C"]:g}。</li>
<li><b>D · 输出指导（output consistency）。</b>在 B 的基础上，让错位图上每个位置的变化概率接近原图预测，用均方误差（mean squared error）衡量偏差。辅助项权重为 {cal["output_weight"]:.6g}。</li></ul>
<p>C 和 D 都把原图分支的参考值固定，用额外提示调整错位图分支。三组从同一本地起始权重出发，使用相同的训练图块、出现顺序、优化器和每步随机种子，各续训 {training["steps"]:,} 步。取最后一步的权重评分。预测新图时都只需一对影像。</p>
<p class="lead">{escape(stats["interpretation"])}</p>
<p>把同一个模型在原图与错位图上的 F1 相减，就知道它遇到错位丢了多少分。这次的降幅分别是{drops} 个百分点。与基础方案 B 相比，C 在错位后多保住的分数为 {format_effect(feature_baseline, 3)} 个百分点。这个比较帮助区分「错位图上圈得更准」和「遇到错位时掉分更少」。</p>
<h2>错位时，相对表现有没有额外变化？</h2><p>C−D 比较两套训练方法。C 比较中间特征的方向，D 比较最终概率的数值，两者使用的距离公式和直接影响的网络层也有区别。D−B 衡量单独添加输出指导带来的变化。方括号为场景配对 95% 区间，差值单位均为百分点。</p>
<div class="scroll"><table><thead><tr><th>指标</th><th>比较</th><th>原图</th><th>错位 4 像素</th><th>错位差值减原图差值</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<p>最右列是交互差值（interaction）。例如 C 在原图上领先 D 0.2 个百分点，错位时领先 0.5，交互差值就是 +0.3。正值表示 C 相对 D 的表现随错位而改善，即使两组的绝对分数都可能下降。</p>
<h2>建筑圈得准不准？</h2><p>F1 综合少误报和少漏检两个方面。IoU 用预测与标注的重叠面积除以两者覆盖的总面积。精确率是圈出的像素里有多少真的变了，召回率是实际变化的像素里找到了多少。上述指标越高越好。无变化图块看误报率，它表示未变化的像素有多少被错圈，越低越好。</p>{tables(stats)}
<h2>为什么要先校准指导力度？</h2><p>两个辅助项的数值单位不同。同样乘 0.1，给某层参数的推动力仍可能相差很大。正式训练前，固定起始权重，在同一批 {cal["summary"]["n"]} 个训练步骤的图块和位移上，测量两种指导在 <code>{escape(training["gradient_probe"])}</code> 上产生的梯度。梯度大小表示这条提示倾向把参数往前推多用力。</p>
<p>把每一步的梯度长度平方后相加，调整 D 的权重，让 D 与加权后的 C 在这些样本上的总量相近。校准后 D/C 的平方和比为 {cal["summary"]["matched_energy_ratio"]:.5f}，目标为 1。校准只用训练图块。这个匹配约束了起点的一处参数，训练展开以后两种提示的力度和方向都可以不同。</p>
<h3>真正训练时的力度</h3><p>下面从 C、D 各自真实训练历史的前 {training["gradient_probe_steps"]} 步读取。每一步用「额外提示的梯度长度 ÷ 人工标注监督的梯度长度 × 100%」衡量。在监督梯度很小时，比例可能变大，所以单列有变化和无变化样本，并给出中位数及中间一半样本的范围。</p>{gradient_table(stats)}
<h2>三个预先选定的验证图块</h2><p>沿用先导实验按起始模型选定的三个图块。预测叠在第一期影像上，绿色为正确检出，橙色为误报，蓝色为漏检。每张图只显示计入评分的中央区域。</p>{cases}
<h2>这次比较能回答到哪里？</h2><p>LEVIR-CD 验证集共有 64 个原始场景、1,024 对图块。第二期影像沿预先分配的上下左右方向之一平移 4 像素，第一期和标注固定。位移边缘使用镜像填充，评分统一裁去四边各 16 像素。中央 224×224 区域内，将变化概率大于 0.5 的像素判为变化，再合并像素计数计算指标。有无变化图块按整块标注分组。</p>
<p>配对自助法（paired bootstrap）每次抽取整幅场景并保留其全部图块，三组模型和两种输入使用相同的抽样，重复 {BOOTSTRAPS:,} 次（随机种子 {BOOT_SEED}）。区间衡量验证场景的抽样波动。校准和续训只用训练集，打分使用独立划分的验证集。训练随机种子为 {training["seed"]}，换种子后的波动尚待测量。真实拍摄中的错位和原论文完整训练预算下的测试集表现也需要另行验证。</p></main></body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--prior-counts", type=Path, default=FULL / "counts.csv")
    parser.add_argument("--dataset", type=Path, help="LEVIR-CD root containing val/")
    parser.add_argument("--html", type=Path, default=HERE.parents[1] / "outputs" / "Change3D-输出与感知帧指导对照.html")
    args = parser.parse_args()
    counts, plan, training, manifests, cases, calibration = load_trial(args.run, args.prior_counts)
    total = sum(len(group) for group in plan.values())
    changed = sum(record[0] for group in plan.values() for record in group.values())
    keys = ("f1", "iou", "precision", "recall")
    groups = {"all": group_results(counts.sum(axis=0), keys, total),
              "changed": group_results(counts[1], keys, changed),
              "unchanged": group_results(counts[0], ("fpr",), total - changed)}
    stats = {"groups": groups, "primary_contrast": MAIN, "auxiliary_contrast": AUX,
             "bootstrap": {"unit": "paired original scene", "draws": BOOTSTRAPS, "seed": BOOT_SEED,
                           "interval": "percentile, 95%", "unit_of_differences": "percentage points"},
             "counts_axis_order": [list(ARMS), list(CONDITIONS), list(CONFUSION)], "training": training,
             "validation": manifests, "calibration": calibration, "actual_train_gradient_ratio": actual_probes(args.run, training),
             "training_seeds": [training["seed"]], "examples": cases}
    stats["interpretation"] = interpretation(stats)
    case_html = case_cards(stats, args.run, Path(args.dataset or training["dataset"]) / "val")
    html = render(stats, case_html)
    args.html.parent.mkdir(parents=True, exist_ok=True)
    temp = args.html.with_name(f".{args.html.name}.{os.getpid()}.tmp")
    try:
        temp.write_text(html, encoding="utf-8")
        write_json(args.run / "output_comparison.json", stats)
        temp.replace(args.html)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Report: {args.html}")


if __name__ == "__main__":
    main()
