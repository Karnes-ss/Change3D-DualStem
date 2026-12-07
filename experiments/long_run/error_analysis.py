"""Validation-only structure deciles, component recall and fixed-rule error examples."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from analysis_validation import RUNS, g, load_model, save, scenes_for, setup

TYPES = ("area_4x", "area_8x", "noise_s20")
VIEWS = ["clean"] + [f"{side}_{kind}" for kind in TYPES for side in ("old", "new")]
STRENGTH = ("old", "new", "minimum")
AREA = ("<64", "64-255", "256-1024", ">1024")
RATIO = ("<0.8", "0.8-1.25", ">1.25")


def structure(image):
    rgb = image.numpy().transpose(1, 2, 0)*.5+.5
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dx = cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)
    dy = cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)
    return cv2.blur(cv2.magnitude(dx,dy),(9,9))


def strengths(pre,post):
    a,b = structure(pre),structure(post)
    return a,b,np.minimum(a,b)


def deciles(data, ids, folder):
    # Exact order statistics on disk; avoid keeping all clean pixels in RAM.
    paths = [Path(folder)/(s+".bin") for s in STRENGTH]
    with ExitStack() as handles:
        streams = [handles.enter_context(p.open("wb")) for p in paths]
        for i in ids:
            images,label = data[int(i)]
            valid = label.numpy().squeeze()==0
            for stream,s in zip(streams,strengths(images[:3],images[3:])):
                s[valid].tofile(stream)
    limits = []
    for path in paths:
        values = np.memmap(path,dtype=np.float32,mode="r+")
        indices = (len(values)-1)*np.arange(1,10)/10
        lo,hi = np.floor(indices).astype(int), np.ceil(indices).astype(int)
        values.partition(np.unique(np.r_[lo,hi]))
        limits.append(values[lo].astype(float)+(indices-lo)*(values[hi]-values[lo]))
        del values
    return limits


def components(mask, strength):
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
    area=stats[1:,cv2.CC_STAT_AREA]
    sums=[np.bincount(labels.ravel(),weights=x.ravel(),minlength=n)[1:] for x in strength[:2]]
    old,new=sums
    ratio=np.divide(new,old,out=np.ones_like(old),where=old>0)
    ratio[(old==0)&(new>0)]=np.inf
    return labels,area,ratio


def inputs(pre,post,ids,view):
    if view=="clean":
        return pre,post
    side, kind=view.split("_",1)
    apply=g.DEGRADATIONS[kind]
    return (apply(pre,ids),post) if side=="old" else (pre,apply(post,ids))


def rgb(x):
    return ((x.cpu().numpy().transpose(1,2,0)*.5+.5)*255).round().clip(0,255).astype(np.uint8)


@torch.inference_mode()
def examples(data,ids,errors,models,folder):
    names=np.array([data.file_list[i] for i in ids])
    order=lambda col: np.lexsort((names,-errors[:,col]))[:4]
    selected=[("top_fp",j,"old_area_8x") for j in order(0)]
    selected += [("top_fn",j,"new_area_8x") for j in order(1)]
    random_ids=np.random.default_rng(0).choice(len(ids),min(4,len(ids)),replace=False)
    selected += [("random",j,("old_area_8x","new_area_8x")[k%2]) for k,j in enumerate(random_ids)]
    folder.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for k,(rule,j,view) in enumerate(selected):
        i=int(ids[j])
        pre,post,target=g.batch(data,[i],"cuda")
        a,b=inputs(pre,post,[i],view)
        truth=target.cpu().numpy().squeeze().astype(bool)
        panels=[rgb(pre[0]),rgb(post[0]),rgb((a if view.startswith("old") else b)[0]),
                np.repeat((truth.astype(np.uint8)*255)[:,:,None],3,axis=2)]
        for run in ("original","mixed","diverse"):
            pred=(models[run].update_bcd(a,b)>.5).cpu().numpy().squeeze()
            pic=np.zeros((*truth.shape,3),dtype=np.uint8)
            pic[truth & pred]=255
            pic[pred & ~truth]=[255,0,0]
            pic[truth & ~pred]=[0,100,255]
            panels.append(pic)
        h,w=truth.shape
        canvas=Image.new("RGB",(w*7,h+50),"white")
        draw=ImageDraw.Draw(canvas)
        draw.text((4,2),f"{names[j]} | {rule} | {view} | red: false positive, blue: false negative",fill="black")
        for col,(title,panel) in enumerate(zip(("Old clean","New clean","Degraded input","Ground truth","Original","Mixed","Diverse"),panels)):
            draw.text((col*w+4,25),title,fill="black")
            canvas.paste(Image.fromarray(panel),(col*w,50))
        path=folder/f"{k+1:02d}_{rule}_{names[j]}"
        canvas.save(path)
        assert path.stat().st_size<2_000_000
        manifest.append(dict(file=path.name,rule=rule,tile=str(names[j]),view=view))
    return manifest


def report_components(hits, areas, ratios, component_scenes, all_scenes, configs):
    group_ids=[np.searchsorted([64,256,1025],areas,side="right"),
               (ratios>=.8).astype(int)+(ratios>1.25)]
    rng=np.random.default_rng(1701)
    weights=rng.multinomial(len(all_scenes),np.full(len(all_scenes),1/len(all_scenes)),10000)
    recall={run:arr/areas[:,None] for run,arr in hits.items()}
    groups={}
    contrasts={}
    for group_key,keys,gids in zip(("area","ratio"),(AREA,RATIO),group_ids):
        groups[group_key]={}
        for i,key in enumerate(keys):
            ix=gids==i
            n=int(ix.sum())
            avg={run:dict(zip(VIEWS,arr[ix].mean(axis=0).tolist())) if n else dict.fromkeys(VIEWS) for run,arr in recall.items()}
            groups[group_key][key]=dict(count=n,mean_component_recall=avg)
            if group_key!="ratio" or not n:
                continue
            scenes=component_scenes[ix]
            counts=np.bincount(scenes,minlength=len(all_scenes))
            divisor=weights@counts
            valid=divisor>0
            for arm in sorted({c["arm"] for c in configs.values()}):
                selected=[r for r in configs if configs[r]["arm"]==arm]
                for kind in TYPES:
                    old,new=[VIEWS.index(s+"_"+kind) for s in ("old","new")]
                    ds=np.stack([recall[r][ix,old]-recall[r][ix,new] for r in selected])
                    per_scene=np.bincount(scenes,weights=ds.mean(axis=0),minlength=len(all_scenes))
                    boot=100*(weights[valid]@per_scene)/divisor[valid]
                    contrasts.setdefault(arm,{}).setdefault(kind,{})[key]=dict(
                        by_seed={configs[r]["seed"]:float(100*x.mean()) for r,x in zip(selected,ds)},
                        mean=float(100*ds.mean()),scene_ci95=np.percentile(boot,[2.5,97.5]).tolist(),
                        valid_draws=int(valid.sum()))
    return groups,contrasts


@torch.inference_mode()
def main():
    args,configs,cfg,data,ids=setup("error_analysis")
    cv2.setNumThreads(1)
    with TemporaryDirectory() as temp:
        thresholds=deciles(data,ids,temp)
    models={r:load_model(r,cfg) for r in configs}
    den=np.zeros((3,10),dtype=np.int64)
    fp={r:np.zeros((len(VIEWS),3,10),dtype=np.int64) for r in models}
    top=np.zeros((len(ids),2),dtype=np.int64)
    names=[];areas=[];ratios=[];tile_index=[]
    hits={r:[] for r in models}
    for offset in range(0,len(ids),args.batch_size):
        indices=ids[offset:offset+args.batch_size]
        pre,post,target=g.batch(data,indices,"cpu")
        info=[]
        for j,idx in enumerate(indices):
            truth=target[j].numpy().squeeze().astype(bool)
            s=strengths(pre[j],post[j])
            bins=np.stack([np.searchsorted(c,x,side="right") for c,x in zip(thresholds,s)]).astype(np.uint8)
            for z,row in enumerate(bins):
                den[z]+=np.bincount(row[~truth],minlength=10)
            labels,area,ratio=components(truth,s)
            info.append((truth,bins,labels,area))
            names.append(data.file_list[idx]);areas.extend(area);ratios.extend(ratio);tile_index.extend([offset+j]*len(area))
        a,b=pre.cuda(),post.cuda()
        for run,model in models.items():
            local=[np.zeros((len(row[3]),len(VIEWS)),dtype=np.int32) for row in info]
            for v,view in enumerate(VIEWS):
                p,q=inputs(a,b,indices,view)
                pred=(model.update_bcd(p,q)>.5).reshape(len(indices),*a.shape[-2:]).cpu().numpy()
                for j,(truth,bins,labels,area) in enumerate(info):
                    wrong=pred[j] & ~truth
                    for z,row in enumerate(bins):
                        fp[run][v,z]+=np.bincount(row[wrong],minlength=10)
                    local[j][:,v]=np.bincount(labels[pred[j]],minlength=len(area)+1)[1:]
                    if run=="mixed" and view=="old_area_8x": top[offset+j,0]=wrong.sum()
                    if run=="mixed" and view=="new_area_8x": top[offset+j,1]=(truth & ~pred[j]).sum()
            hits[run].extend(local)
        if offset%64==0:
            print(f"Error analysis {offset+len(indices)}/{len(ids)} tiles",flush=True)
    hits={r:np.concatenate(v) for r,v in hits.items()}
    areas=np.asarray(areas);ratios=np.asarray(ratios);tile_index=np.asarray(tile_index,dtype=int)
    scenes,scene_index=np.unique(scenes_for(data,ids),return_inverse=True)
    groups,contrast=report_components(hits,areas,ratios,scene_index[tile_index],scenes,configs)
    rates={r:{v:{s:[float(x/y) if y else None for x,y in zip(arr[k,z],den[z])] for z,s in enumerate(STRENGTH)} for k,v in enumerate(VIEWS)} for r,arr in fp.items()}
    manifest=[]
    if {"original","mixed","diverse"}<=models.keys():
        # The pilot keeps figures/; other output stems (e.g. the official runs) get their own folder.
        figures="figures" if args.out=="error_analysis" else f"figures_{args.out}"
        folder=g.HERE/(figures if not args.limit else "runs/smoke_figures")
        manifest=examples(data,ids,top,models,folder)
    result=dict(split="val",views=VIEWS,tiles=names,scenes=len(scenes),runs=list(configs),
                thresholds=dict(zip(STRENGTH,[v.tolist() for v in thresholds])),
                true_unchanged_bin_counts=dict(zip(STRENGTH,den.tolist())),false_positive_rate=rates,
                component_tile_index=tile_index.tolist(),component_area=areas.tolist(),
                evidence_ratio=[float(r) if np.isfinite(r) else "infinity" for r in ratios],
                component_true_positive={r:v.tolist() for r,v in hits.items()},
                component_groups=groups,old_minus_new_recall_pp=contrast,examples=manifest)
    save(g.HERE/(args.out+".json"),result)


if __name__=="__main__":
    main()
