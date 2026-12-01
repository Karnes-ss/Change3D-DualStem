"""Chinese HTML section for the completed matched-scale validation trial."""
from html import escape

import numpy as np
from PIL import Image


NAMES = {"original":"原版图像增强", "mixed":"原版增强＋随机低清", "detail":"相同增强＋感知帧修正"}
CONDITIONS = {"clean":"两期都清晰", "old_2x":"旧图 2 倍低清", "new_2x":"新图 2 倍低清",
              "old_4x":"旧图 4 倍低清", "new_4x":"新图 4 倍低清"}


def table(headers, rows):
    heading = "".join(f"<th scope=\"col\">{escape(v)}</th>" for v in headers)
    body = []
    for first,*other in rows:
        data = "".join(f"<td>{escape(str(v))}</td>" for v in other)
        body.append(f'<tr><th scope="row">{escape(str(first))}</th>{data}</tr>')
    return f'<div class="scroll"><table><thead><tr>{heading}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def f1_row(label, data):
    values = [data[v]["F1"] for v in CONDITIONS]
    return [label] + [f"{x:.2f}" for x in values] + [f"{np.mean(values[1:]):.2f}"]


def examples(directory, data, seed, selected, image_tag, error_image):
    from screen import lower_resolution, rgb
    titles = {"sparse":"小片变化","substantial":"大片变化","empty":"无标注变化"}
    panels = []
    for kind,title in titles.items():
        name = selected[kind]
        with Image.open(data / "t1" / name) as im:
            early = im.convert("RGB")
        coarse = lower_resolution(rgb(data/"t2"/name,"cpu"),4)[0].permute(1,2,0)
        late = Image.fromarray(((coarse+1)*127.5).round().clamp(0,255).byte().numpy())
        with Image.open(data / "label" / name) as im:
            truth = np.array(im.convert("L"))>0
        cards = [("旧图",early),("新图 4 倍低清",late),("人工标注",Image.fromarray(truth.astype(np.uint8)*255))]
        for arm,label in (("mixed","随机低清"),("detail","加入感知帧修正")):
            file = directory / str(seed) / arm / "val" / "examples" / f"new_4x_{name}"
            with Image.open(file) as im:
                predicted = np.array(im.convert("L"))>0
            cards.append((label,error_image(truth,predicted)))
        images = "".join(f'<figure>{image_tag(img, name+" "+label)}<figcaption>{escape(label)}</figcaption></figure>'
                         for label,img in cards)
        opened = " open" if kind=="sparse" else ""
        panels.append(f'<details{opened}><summary>{title} · {escape(name)}</summary><div class="images">{images}</div></details>')
    return ("<h3>同一块地，两种模型圈出了什么？</h3>"
            f"<p>用实验开始前已按标签面积选定的三个验证图块，展示种子 {seed} 的结果。"
            "点击标题展开。右侧两幅图使用相同颜色表示预测与标签的关系。</p>"
            '<p class="legend"><span class="tp">● 命中</span><span class="fp">● 误报</span><span class="fn">● 漏检</span></p>'
            +"".join(panels))


def section(study, directory, data, selected, image_tag, error_image):
    av = study["means"]
    cases = [f1_row(name,av[arm]) for arm,name in NAMES.items()]
    headers = ["训练方法",*CONDITIONS.values(),"四种单侧低清平均"]
    main_table = table(headers,cases)
    raw = [f1_row(f"{name} · {seed}",study["scores"][f"{seed}/{arm}"])
           for seed in study["seeds"] for arm,name in NAMES.items()]
    seed_table = table(headers,raw)
    exposures = []
    for seed in study["seeds"]:
        train = study["training"][str(seed)]
        by_date = train["mixed_physical_date_counts"]
        exposures.append([str(seed), str(train["random_exchanges"]), *[str(by_date[v]) for v in CONDITIONS]])
    exposure_table = table(["种子","训练时换序次数",*CONDITIONS.values()],exposures)
    primary = study["contrasts"]["detail_minus_mixed"]["mean_four_F1"]
    augmentation = study["contrasts"]["mixed_minus_original"]["mean_four_F1"]
    lo,hi = primary["scene_ci95"]
    per = "、".join(f"{v:+.2f}" for v in primary["per_seed"])
    single = len(study["seeds"]) == 1
    run_label = f'单个训练种子 {study["seeds"][0]}' if single else '两个训练种子'
    per_seed_text = '' if single else f'两次分别为 {per}。'
    averaging = '本轮报告一个训练种子。' if single else '再对两次独立续训取平均。'
    if single:
        reading = "区间仅反映验证场景的抽样波动。一个训练种子还不能判断这项差异能否重复。"
    elif min(primary["per_seed"]) <= 0 <= max(primary["per_seed"]):
        reading = "两次训练的改动效果方向不一致。"
    elif lo <= 0 <= hi:
        reading = "按场景配对计算的区间覆盖零。"
    elif hi < 0:
        reading = "这轮训练中，加入修正后的四种低清条件平均 F1 下降。"
    else:
        reading = "这轮训练中，两次都观察到正向收益，配对场景区间也位于零以上。"
    denominator = int(av["mixed"]["clean"]["small_gt"])
    empty = int(av["mixed"]["clean"]["empty_tiles"])
    empty_scenes = int(av["mixed"]["clean"]["empty_scenes"])
    rows = []
    for v,label in CONDITIONS.items():
        hits = []
        for arm in ("mixed","detail"):
            hits.append("、".join(str(study["scores"][f"{s}/{arm}"][v]["small_hits"]) for s in study["seeds"]))
        rows.append([label,*hits,f'{av["mixed"][v]["Recall"]:.2f} / {av["detail"][v]["Recall"]:.2f}',
                     f'{av["mixed"][v]["empty_fp_per_million"]:,.0f} / {av["detail"][v]["empty_fp_per_million"]:,.0f}',
                     f'{av["mixed"][v]["empty_scene_fp_pixels"]:,.1f} / {av["detail"][v]["empty_scene_fp_pixels"]:,.1f}'])
    small_table = table(["验证图像","小区域找回数 · 随机低清","小区域找回数 · 加入修正",
                         "变化像素召回率（%）· 增强 / 修正","无变化图块误报像素（每百万）· 增强 / 修正",
                         "无变化整景误报像素总数 · 增强 / 修正"],rows)
    scale_rows=[]
    for v in list(CONDITIONS)[1:]:
        both = f"both_{v[-2:]}"
        scale_rows.append([CONDITIONS[v],f'{av["mixed"][v]["F1"]:.2f}',f'{av["mixed"][both]["F1"]:.2f}',
                           f'{study["both_low_minus_single_F1"][v]["mean"]:+.2f}'])
    metadata_table=table(["原来的输入","一张清晰、一张低清","两张同样低清","F1 差（点）"],scale_rows)
    return (f'<section id="scale-results"><h2>2 倍、4 倍低清的同预算训练对照</h2>'
            f'<p>本次结果使用{run_label}。三组均采用作者的几何增强和随机换序。从同一个本地起始权重再训练 1,000 步，'
            f'每个随机种子的三组使用完全相同的 1,000 对图块。验证覆盖 {study["scenes"]} 个完整场景，'
            f'共 {study["tiles"]:,} 对图块。测试集保留至方法定稿。</p>'
            '<h3>变化像素 F1（%）</h3>'
            f'{main_table}<p>训练见过不同倍率后，四种低清条件的平均 F1 相对原版图像增强改变 '
            f'{augmentation["mean"]:+.2f} 个点。在相同低清增强上加入感知帧修正，额外改变 '
            f'<strong>{primary["mean"]:+.2f} 个点</strong>。{per_seed_text}按场景配对重抽样的 95% 区间为 '
            f'[{lo:+.2f}, {hi:+.2f}]。{reading}</p>'
            f'<p class="small">各条件汇总所有图块的像素计算 F1。{averaging}最后一列给四种低清条件相同权重。'
            '区间由 10,000 次场景重抽样得到，反映这批场景上的不确定性，训练种子固定。</p>'
            f'<details><summary>查看每次训练的 F1</summary>{seed_table}</details>'
            f'<h3>小区域漏检与无变化图块误报</h3><p>验证集中有 {denominator} 处面积最多为 256 像素的标注变化区域。'
            '把图块拼回原始场景，再与预测一对一匹配，重叠度 IoU 至少 0.5 算找回。每格列出各次训练找回的数量。'
            f'共有 {empty} 张图块完全没有标注变化，整幅场景完全没有标注变化的有 {empty_scenes} 个。</p>{small_table}'
            f'<details><summary>查看把清晰一侧也降到同一分辨率的对照</summary><p>使用同一普通低清增强模型的权重，'
            '比较保留清晰图和同时降低两张图的分辨率。这是一种同样可以使用已知倍率的简单参照。</p>'
            f'{metadata_table}</details>'
            f'<h3>这一处结构改动怎样工作</h3><p>保留 Change3D 原有的变化特征。在最浅两层上，'
            f'先把清晰一侧的特征按模拟倍率平滑，再比较两期影像。模型用两期的粗略差异，为清晰一侧剩下的细节分配权重，'
            f'把两路信息加回感知帧。新增 {study["new_parameters"]:,} 个可训练参数。实验时只向模型提供两张实际输入以及'
            '哪一侧较粗、倍率是多少。应用到其他影像时，需要同类分辨率信息。</p>'
            '<p class="small">低清增强组与新模块组各有 500 次清晰输入；其余 500 次按两个倍率和两个输入位置均分。'
            '把指定照片的每 2×2 或 4×4 像素块取平均，再用双线性插值放回原尺寸。验证保留真实拍摄顺序，判定阈值为 0.5。'
            '本轮使用单一数据集、模拟退化和短训权重。</p>'
            f'<details><summary>查看训练中实际哪一期照片被降清晰度</summary>'
            f'<p>作者的增强会随机交换前后照片。此表按拍摄日期还原训练样本的数量；同一种子下，普通低清增强与感知帧修正所见图像相同。</p>{exposure_table}</details>'
            +examples(directory,data,study["seeds"][0],selected,image_tag,error_image)+'</section>')
