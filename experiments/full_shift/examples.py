"""Show three previously untested validation tiles under the two paired conditions."""
import base64
import csv
import io
import json
import sys
from html import escape
from pathlib import Path
from types import SimpleNamespace
from evaluate import ROOT, rgb, torch, F, Image, np

def f1(row):
    tp,fp,fn=[int(row[key]) for key in ("tp","fp","fn")]
    return 200*tp/(2*tp+fp+fn)

def png(image):
    stream=io.BytesIO()
    Image.fromarray(image).save(stream,format="PNG")
    return "data:image/png;base64,"+base64.b64encode(stream.getvalue()).decode()

def main():
    settings=json.loads((ROOT/"protocol.json").read_text(encoding="utf8"))
    sys.path.insert(0,settings["repo"])
    from model.trainer import Trainer
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cfg=SimpleNamespace(dataset="LEVIR-CD",num_perception_frame=1,num_class=1,
                        in_height=256,in_width=256,device="cpu",pretrained=settings["backbone"])
    model=Trainer(cfg).cpu().float()
    model.load_state_dict(torch.load(settings["checkpoint"],map_location="cpu"),strict=True)
    model.eval()
    by={}
    with (ROOT/"counts.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["pilot"]=="0" and int(row["tp"])+int(row["fn"])>0:
                by.setdefault(row["tile"],{})[int(row["shift"])]=row
    names=sorted(by,key=lambda n:(f1(by[n][4])-f1(by[n][0]),n))
    data=Path(settings["dataset"])/"val"
    blocks=['<h2>在同一个图块上看预测变化</h2><p>从此前未测、裁边后仍含变化的图块中，按 4 像素相对原图的单块 F1 变化排序，选取第 10、50 和 90 百分位附近的例子。请从左到右对照前期图、后期图、原图预测、错位预测。绿色表示正确检出的变化，橙色表示误报，蓝色表示漏检。</p>']
    with torch.inference_mode():
        for percentile in (10,50,90):
            name=names[round((len(names)-1)*percentile/100)]
            pair=by[name]
            a,b=rgb(data/"t1"/name),rgb(data/"t2"/name)
            pad=F.pad(b,(4,4,4,4),mode="reflect")
            with Image.open(data/"label"/name) as im:
                gt=np.array(im.convert("L"))[16:-16,16:-16]>0
            pics=[]
            for folder in ("t1","t2"):
                with Image.open(data/folder/name) as im:
                    pics.append(np.array(im.convert("RGB"))[16:-16,16:-16])
            for k in (0,4):
                row=pair[k]
                dx,dy=int(row["dx"]),int(row["dy"])
                y,x=4-k*dy,4-k*dx
                p=model.update_bcd(a,pad[:,:,y:y+256,x:x+256])[0,0,16:-16,16:-16].numpy()>.5
                actual=np.bincount((gt*2+p).ravel(),minlength=4)
                assert np.array_equal(actual,[int(row[z]) for z in ("tn","fp","fn","tp")])
                overlay=(pics[0]*.55).astype("uint8")
                overlay[p & gt]=[46,189,118]
                overlay[p & ~gt]=[250,127,55]
                overlay[~p & gt]=[75,150,250]
                pics.append(overlay)
            address=png(np.concatenate(pics,axis=1))
            blocks.append(f'<figure style="margin:1.4em 0"><figcaption><b>{escape(name)}</b> · 第 {percentile} 百分位附近 · 原图 F1 {f1(pair[0]):.2f}% → 错位后 {f1(pair[4]):.2f}%</figcaption><img style="width:100%;height:auto" alt="前期图、后期图、原图预测和错位预测的对照" src="{address}"></figure>')
    (ROOT/"examples.html").write_text("\n".join(blocks),encoding="utf8")

if __name__=="__main__":
    main()
