from pathlib import Path
import csv,json,collections,base64,io,zipfile
from html import escape
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import binary_dilation, binary_erosion
root=Path("work/shift_probe")
run=root/"run"
out=Path("outputs")
meta=json.loads((run/"protocol.json").read_text(encoding="utf8"))
rows=list(csv.DictReader((run/"tiles.csv").open(encoding="utf8")))
by={(r["mode"],r["tile"],int(r["shift"])):r for r in rows}
names=sorted({r["tile"] for r in rows})
shifts=[0,1,2,4]
assert len(by)==len(rows)==len(names)*8
scenes=sorted({r["scene"] for r in rows})
assert len(scenes)==meta["scene_count"]
table=[]; results={}
def summarize(mode,metric,den):
    rates=np.array([[int(by[mode,n,k][metric])*100/int(by[mode,n,k][den]) for k in shifts] for n in names])
    deltas=rates[:,-1]-rates[:,0]
    grouped=np.array([deltas[[by[mode,n,0]['scene']==scene for n in names]].mean() for scene in scenes])
    boots=np.random.default_rng(20261121).choice(grouped,(10000,len(grouped)),replace=True).mean(axis=1)
    return dict(rates=rates.mean(axis=0).tolist(),delta=float(deltas.mean()),scene_delta=float(grouped.mean()),ci=np.percentile(boots,[2.5,97.5]).tolist(),higher=int((grouped>0).sum()),lower=int((grouped<0).sum()),equal=int((grouped==0).sum()),tiles_higher=int((deltas>0).sum())),deltas
fig,ax=plt.subplots(figsize=(7.4,3.5),dpi=130)
for mode,label,style in [('real','Two capture dates','#176754'),('copy','Same image copied','#a05531')]:
    s,delta=summarize(mode,'fp','pixels')
    inner,_=summarize(mode,'fp_inner32','pixels_inner32')
    results[mode]=dict(main=s,inner=inner)
    if mode=='real':rd=delta
    table.append('<tr><th>'+('真实两期' if mode=='real' else '同图复制')+'</th>'+''.join(f'<td>{r:.3f}%</td>' for r in s['rates'])+f'<td>{s["delta"]:+.3f}</td></tr>')
    ax.plot(shifts,s['rates'],marker='o',label=label,color=style,linewidth=2)
ax.set_xticks(shifts);ax.set_xlabel('Added translation (pixels)');ax.set_ylabel('False-positive pixels (%)');ax.grid(alpha=.23);ax.legend(frameon=False);ax.set_ylim(bottom=0);fig.tight_layout()
def uri(b):
    return 'data:image/png;base64,'+base64.b64encode(b).decode()
bio=io.BytesIO();fig.savefig(bio,format='png');plt.close(fig)
curve=uri(bio.getvalue())
data=Path(meta['dataset'])/'val'
order=np.argsort(rd,kind='stable'); samples=''
for i,tag in [(order[len(order)//2],'中位案例'),(order[int(.9*(len(order)-1))],'增幅约第 90 百分位案例')]:
    name=names[i];r=by['real',name,0];dx=int(r['dx_unit']);dy=int(r['dy_unit'])
    first=np.array(Image.open(data/'t1'/name).convert('RGB')); second=np.array(Image.open(data/'t2'/name).convert('RGB')); pics=[]
    for k in [0,4]:
        padded=np.pad(second,((4,4),(4,4),(0,0)),mode='reflect')
        shown=padded[4-k*dy:260-k*dy,4-k*dx:260-k*dx].copy()
        pred=np.unpackbits(np.load(run/'examples'/f'{name}.{k}.npz')['mask']).reshape(256,256).astype(bool)
        shown[pred]=(shown[pred]*.3+np.array([250,40,50])*.7).astype('uint8');pics.append(shown)
    panel=np.concatenate([im[16:-16,16:-16] for im in [first,second,*pics]],axis=1)
    stream=io.BytesIO();Image.fromarray(panel).save(stream,format='png')
    samples+=f'<h3>{tag} · {escape(name)}</h3><img src="{uri(stream.getvalue())}"><p>从左到右：前期图、后期图、原始预测叠加、偏移 4 像素预测叠加。红色是预测为变化的像素，本组标注全为未变化。误报率变化 {rd[i]:+.3f} 个百分点。</p>'
rs=results['real']['main'];cs=results['copy']['main']; ci=rs['ci']
tn,fp,fn,tp=meta['confusion'];f1=100*2*tp/(2*tp+fp+fn)
print(json.dumps(dict(count=len(names),scenes=len(scenes),negative_pool=meta['negative_pool'],sanity_F1=f1,summary=results),ensure_ascii=False))
directional=''.join(f'<li>{label}：{np.mean([rd[j] for j,n in enumerate(names) if (int(by["real",n,0]["dx_unit"]),int(by["real",n,0]["dy_unit"]))==direction]):+.3f} 个百分点</li>' for direction,label in [((1,0),'向右'),((-1,0),'向左'),((0,1),'向下'),((0,-1),'向上')])
pos=list(csv.DictReader((run/'positive.csv').open()))
assert len(pos)==4*len(meta['sanity'])
posrows=[]
pos_summary={}
for k in shifts:
    level=[r for r in pos if int(r['shift'])==k]
    tn1,fp1,fn1,tp1=[sum(int(r[key]) for r in level) for key in ('tn','fp','fn','tp')]
    values=[100*2*tp1/(2*tp1+fp1+fn1),100*tp1/(tp1+fp1+fn1),100*tp1/(tp1+fp1),100*tp1/(tp1+fn1)]
    pos_summary[k]=values
    posrows.append('<tr><td>'+str(k)+'</td>'+''.join(f'<td>{v:.2f}%</td>' for v in values)+'</tr>')
results['changed_pairs']=pos_summary
print('positive-pair metrics: F1 IoU precision recall',pos_summary)
counts = ('tn','fp','fn','tp')
posby = {(r['tile'],int(r['shift'])):r for r in pos}
fixed = list(csv.DictReader((run/'corrected.csv').open()))
fixedby = {(r['tile'],int(r['shift'])):r for r in fixed}
reg = list(csv.DictReader((run/'registration.csv').open(encoding='utf-8-sig')))
tiles = sorted(meta['sanity'])
assert len(fixedby)==len(fixed)==2*len(tiles) and len(reg)==4*len(tiles)
def vectors(source,k):
    return np.array([[int(source[tile,k][key]) for key in counts] for tile in tiles])
def score(cts):
    tn, fp, fn, tp = cts.T
    return 200.0*tp/np.maximum(2*tp+fp+fn,1)
boot_idx = np.random.default_rng(20261121).integers(0,len(tiles),(10000,len(tiles)))
def compare(a,b):
    point = float(score(b.sum(axis=0))-score(a.sum(axis=0)))
    bootstrap = score(b[boot_idx].sum(axis=1))-score(a[boot_idx].sum(axis=1))
    return dict(delta=point,ci=np.percentile(bootstrap,[2.5,97.5]).tolist())
p0,p4 = vectors(posby,0),vectors(posby,4)
f0,f4 = vectors(fixedby,0),vectors(fixedby,4)
shift_loss, raw_gain, clean_gain = compare(p0,p4),compare(p4,f4),compare(p0,f0)
def change_phrase(d):
    lo,hi = d['ci']
    return f"{d['delta']:+.2f} 个百分点（探索性 95% 区间 {lo:+.2f} 至 {hi:+.2f}）"
aligned_scores = {0:float(score(f0.sum(axis=0))),4:float(score(f4.sum(axis=0)))}
triggered = sum(r['shift']=='0' and (int(r['correction_x'])!=0 or int(r['correction_y'])!=0) for r in reg)
exact = sum(r['shift']=='4' and int(r['correction_x'])==-int(r['injected_x']) and int(r['correction_y'])==-int(r['injected_y']) for r in reg)
results['paired_changed'] = dict(shift_effect=shift_loss,alignment_effect_at_four=raw_gain,alignment_effect_at_zero=clean_gain,aligned_f1=aligned_scores,clean_nonzero=triggered,four_exact=exact)
print('PAIRED',results['paired_changed'])
per_tile_change = score(p4)-score(p0)
example_i = np.argsort(per_tile_change,kind='stable')[len(tiles)//2]
tile=tiles[example_i]
def prediction(k,aligned=False):
    row=fixedby[tile,k]
    suffix='.aligned' if aligned and (int(row['correction_x']) or int(row['correction_y'])) else ''
    bits=np.load(run/'positive_masks'/f'{tile}.{k}{suffix}.npz')['mask']
    return np.unpackbits(bits).reshape(224,224).astype(bool)
with Image.open(data/'label'/tile) as im:
    gt=np.array(im.convert('L'))[16:-16,16:-16]>0
with Image.open(data/'t1'/tile) as im:
    ref=np.array(im.convert('RGB'))[16:-16,16:-16]
with Image.open(data/'t2'/tile) as im:
    after=np.array(im.convert('RGB'))[16:-16,16:-16]
def errors(pred):
    layer=(ref*.48).astype('uint8')
    layer[pred & gt]=(59,184,132)
    layer[pred & ~gt]=(245,109,56)
    layer[~pred & gt]=(99,164,255)
    return layer
panel=np.concatenate([ref,after,errors(prediction(0)),errors(prediction(4)),errors(prediction(4,True))],axis=1)
stream=io.BytesIO();Image.fromarray(panel).save(stream,format='png')
positive_pic=uri(stream.getvalue())
edge_counts=np.zeros((2,2,2),dtype=np.int64)
for name in tiles:
    with Image.open(data/'label'/name) as im:
        full_gt=np.array(im.convert('L'))>0
    edge=(binary_dilation(full_gt,iterations=4)^binary_erosion(full_gt,iterations=4))[16:-16,16:-16]
    actual=full_gt[16:-16,16:-16]
    for i,k in enumerate((0,4)):
        packed=np.load(run/'positive_masks'/f'{name}.{k}.npz')['mask']
        predicted=np.unpackbits(packed).reshape(224,224).astype(bool)
        for j,region in enumerate((edge,~edge)):
            edge_counts[i,j]+=[(predicted & ~actual & region).sum(),(~predicted & actual & region).sum()]
net=edge_counts[1]-edge_counts[0]
for i,conf in enumerate((p0,p4)):
    assert np.array_equal(edge_counts[i].sum(axis=0),conf.sum(axis=0)[1:3])
results['boundary_net_extra_errors']={'near':net[0].tolist(),'outside':net[1].tolist(),'order':['false_positive','false_negative']}
body=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Change3D · 错位预实验</title><style>body{{margin:auto;max-width:900px;padding:3vw 5vw 5rem;font:17px/1.8 'Segoe UI','Microsoft YaHei',sans-serif;color:#18342e;background:#fafbf8}}h1,h2,h3{{line-height:1.4}}h1{{font-size:2.1rem}}h2{{margin-top:2rem}}img{{width:100%;height:auto;background:white}}table{{border-collapse:collapse;min-width:530px;width:100%}}td,th{{border-bottom:1px solid #a7bcb4;padding:.55em;text-align:left}}.scroll{{overflow-x:auto}}small{{color:#4e665d}}</style>
<small>LEVIR-CD · 验证集 · CPU 推理 · 2026-11-21</small><h1>两张航拍图错开几像素，Change3D 还能找准变化的建筑吗？</h1>
<p><b>选题判断：</b>值得研究错位如何影响真实建筑变化的检出与定位。在 24 个含建筑变化的样本中，4 像素偏移使 F1 从 {pos_summary[0][0]:.2f}% 降至 {pos_summary[4][0]:.2f}%。相比之下，123 个无变化标注图块的误报率没有上升。建议先扩大验证样本，再决定是否租卡比较训练方法。</p>
<h2>没有建筑变化时，模型会不会误报？</h2>
<p>在真实双时相、无建筑变化标注的图块上，额外偏移 4 像素后，平均误报率由 <b>{rs['rates'][0]:.3f}%</b> 变为 <b>{rs['rates'][3]:.3f}%</b>。同图复制对照的对应变化为 {cs['delta']:+.3f} 个百分点。</p>
<div class="scroll"><table><thead><tr><th>配对方式</th><th>0 像素</th><th>1 像素</th><th>2 像素</th><th>4 像素</th><th>4−0（百分点）</th></tr></thead>{''.join(table)}</table></div><img alt="两组误报率曲线" src="{curve}">
<h2>误报是否只来自个别图块？</h2><p>在 {len(scenes)} 个原始场景中，真实图对的场景平均误报率有 {rs['higher']} 个上升、{rs['lower']} 个下降、{rs['equal']} 个相等。按场景等权，4 相对 0 像素的增量为 {rs['scene_delta']:+.3f} 个百分点，按场景配对重采样 10,000 次得到的探索性 95% 区间为 [{ci[0]:+.3f}, {ci[1]:+.3f}]。此区间描述该验证样本的波动。</p>
<p>主统计每边裁去 16 像素。改为裁去 32 像素后，真实图对增量为 {results['real']['inner']['delta']:+.3f} 个百分点。同一图块只测一个随机分配的方向，各方向的实际均值如下；方向之间含不同图块，不宜用作方向优劣比较。</p><ul>{directional}</ul>
<h2>含真实建筑变化的补充检查</h2><p>在预先抽取的 {len(meta['sanity'])} 个含变化图块中，仅平移第二期影像，始终以第一期坐标系中的原标注评估；这模拟的是传感影像偏移，考察模型能否在既定参考坐标系下恢复正确变化图。每档使用相同的 224×224 内区，以下是合并像素后的指标，适用于这个正例子集。与含无变化图块的完整验证集分数口径不同。</p>
<div class="scroll"><table><tr><th>偏移（像素）</th><th>F1</th><th>IoU</th><th>精确率</th><th>召回率</th></tr>{''.join(posrows)}</table></div>
<p>4 像素相对原图的 F1 变化为 {change_phrase(shift_loss)}。每个图块来自不同原始场景，区间来自按图块配对抽样 10,000 次，每次合并抽到的像素计数后重新计算 F1。</p>
<p>探索性误差分析：偏移后净增 {net[:,0].sum():,} 个误报像素、{net[:,1].sum():,} 个漏检像素。用标注轮廓向内外各扩 4 像素定义边界带（按上下左右相邻计算），带内约占净新增错误的 {100*net[0].sum()/net.sum():.0f}%。视觉检查时也应关注建筑内部漏检和轮廓外成片的误报。</p>
<h2>在进模型之前自动对齐，能挽回多少？</h2>
<p>相位相关（phase correlation）根据两张图的共同纹理估计整体位移。程序先在灰度图中突出局部纹理，用 Hann 窗减弱边缘影响，再估计平移。匹配响应至少为 0.30 且每轴估计在 ±8 像素内时，按最近整数反向移动第二张图；其余保留原位。估计过程只接收图像。结果按同一批含变化图块计算。</p>
<div class="scroll"><table><tr><th>输入</th><th>直接检测 F1</th><th>先自动对齐 F1</th><th>配对差（百分点）</th></tr>
<tr><td>原始图对</td><td>{pos_summary[0][0]:.2f}%</td><td>{aligned_scores[0]:.2f}%</td><td>{clean_gain['delta']:+.2f}</td></tr>
<tr><td>人工偏移 4 像素</td><td>{pos_summary[4][0]:.2f}%</td><td>{aligned_scores[4]:.2f}%</td><td>{raw_gain['delta']:+.2f}</td></tr></table></div>
<p>4 像素档的 F1 变化为 {raw_gain['delta']:+.4f} 个百分点。{exact}/{len(tiles)} 对恰好抵消注入的位移。原图中有 {triggered}/{len(tiles)} 对被额外移动；原图 F1 的整体变化为 {clean_gain['delta']:+.4f} 个百分点。原始图像的真实配准误差未知。</p>
<h3>一个含建筑变化的实际图块</h3><img alt="两期图像及三种预测的误差图" src="{positive_pic}"><p>图块 {escape(tile)}。按错位前后单块 F1 的变化排序，取中间的案例。从左到右为前期影像、后期影像、原图预测、偏移 4 像素预测、自动校正后的预测。绿为正确检出的变化，橙为误报，蓝为漏检。</p>
<h2>真实验证图对上的预测</h2>{samples}
<h2>实验口径与边界</h2><p>模型使用本地 1,000 步短训练的最佳权重，历史完整验证 F1 为 77.80%。从 {meta['validation_tiles']} 个验证图块中筛得 {meta['negative_pool']} 个全零标注图块，按原始场景随机抽至多 2 块，共 {len(names)} 块。复制组用同一图块的 T1 对 T1，真实组用 T1 对 T2。每块固定一个水平或垂直方向；同一方向比较 0/1/2/4 像素，边界反射填充，阈值固定为 0.5。两组与各档位共用同一内区。真实图对可能包含非建筑变化或标注遗漏，误报以现有标注为准。</p>
<p>同一批 {len(meta['sanity'])} 个含变化图块在未裁边的 256×256 原图上 F1 为 {f1:.2f}%，裁边后的 224×224 原图 F1 为 {pos_summary[0][0]:.2f}%。整个诊断只读取验证集。人工整数平移、单个早期检查点和一次抽样限制了结论范围；还没有测训练增强后的收益。</p>
<h2>作为课程项目怎么继续</h2><p>建议问题：对同一处地点的两期影像，训练时让部分第二期图像随机偏移 1–4 像素，能否让 Change3D 在错位时更准确地标出变化，同时保留原图上的表现？先在 LEVIR-CD 全验证集上复核原图和 4 像素档，再决定是否做同等预算的训练对照。本次 2.83 个百分点是受扰动后的性能损失；训练能挽回多少需另行测量。</p>
<p>对照训练可从相同初始化出发，用相同训练集、顺序、训练步数与原有增强。实验组只增加第二期图像的随机平移，保留一半原始图对，标注固定在第一期参考坐标中。原图和错位条件都报告 F1、IoU、精确率与召回率，方案确定后在测试集做最终评估。展示时在同一个图块切换原图与扰动图，叠加原模型和改进模型的预测，让观众看清具体哪些像素找回来了。</p></html>"""
(out/'Change3D-错位预实验.html').write_text(body,encoding='utf8')
(root/'statistics.json').write_text(json.dumps(results,indent=2),encoding='utf8')
with zipfile.ZipFile(out/'Change3D-错位预实验-复核材料.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in [root/'diagnose.py',root/'report.py',root/'positive.py',root/'registration.py',root/'corrected.py',run/'registration.csv',run/'corrected.csv',run/'positive.csv',root/'README.txt',run/'protocol.json',run/'tiles.csv',root/'statistics.json']:
        z.write(p,p.relative_to(root))
    for p in (run/'examples').glob('*.npz'):
        z.write(p,p.relative_to(root))
    for p in (run/'positive_masks').glob('*.npz'):
        z.write(p,p.relative_to(root))

