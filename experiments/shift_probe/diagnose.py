"""CPU-only, scene-balanced validation of the existing Change3D checkpoint."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
import argparse, csv, json, random, sys
from pathlib import Path
from collections import defaultdict
from types import SimpleNamespace
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--pretrained",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    sys.path.insert(0,str(args.repo))
    from model.trainer import Trainer
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    seed=20261121
    rng=random.Random(seed)
    data=args.dataset/"val"
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    vis=out/"examples"
    vis.mkdir(exist_ok=True)
    cfg=SimpleNamespace(dataset="LEVIR-CD",num_perception_frame=1,num_class=1,in_height=256,in_width=256,device="cpu",pretrained=str(args.pretrained))
    model=Trainer(cfg).cpu().float()
    model.load_state_dict(torch.load(args.checkpoint,map_location="cpu"),strict=True)
    model.eval()
    def read(folder,name):
        with Image.open(data/folder/name) as im: return np.array(im.convert("RGB"))
    def tensor(arr):
        return torch.from_numpy(arr).permute(2,0,1)[None].float().div(255.).sub(.5).div(.5)
    def mask(a,b):
        return model.update_bcd(a,b)[0,0].numpy()>.5
    groups=[defaultdict(list),defaultdict(list)]
    for path in sorted((data/"label").glob("*.png")):
        with Image.open(path) as im: pos=np.asarray(im).max()>0
        scene=path.stem.rsplit("_",2)[0]
        groups[int(pos)][scene].append(path.name)
    selected=[]
    for scene,files in sorted(groups[0].items()):
        selected.extend((scene,f) for f in rng.sample(files,min(2,len(files))))
    rng.shuffle(selected)
    directions=[(1,0),(-1,0),(0,1),(0,-1)]*((len(selected)+3)//4)
    directions=directions[:len(selected)];rng.shuffle(directions)
    sanity=[]
    scenes=sorted(groups[1]);rng.shuffle(scenes)
    for scene in scenes[:24]: sanity.append(rng.choice(groups[1][scene]))
    print('VAL PILOT',len(selected),'negative tiles',len(groups[0]),'scenes;',len(sanity),'positive controls',flush=True)
    cm=np.zeros(4,dtype=np.int64)
    with torch.inference_mode(),(out/"tiles.csv").open("w",newline="",encoding="utf-8") as fp:
        writer=csv.writer(fp)
        writer.writerow(('scene','tile','mode','dx_unit','dy_unit','shift','fp','pixels','fp_inner32','pixels_inner32'))
        for name in sanity:
            gt=np.array(Image.open(data/"label"/name).convert("L"))>0
            pred=mask(tensor(read("t1",name)),tensor(read("t2",name)))
            cm+=np.bincount((gt*2+pred).ravel(),minlength=4)
        print('positive-control confusion',cm.tolist(),flush=True)
        for idx,((scene,name),(dx,dy)) in enumerate(zip(selected,directions)):
            before=read("t1",name); after=read("t2",name); a=tensor(before)
            for mode,img in [('copy',before),('real',after)]:
                b=tensor(img)
                pad=F.pad(b,(4,4,4,4),mode='reflect')
                for k in (0,1,2,4):
                    x=4-k*dx;y=4-k*dy
                    pair=pad[:,:,y:y+256,x:x+256]
                    pred=mask(a,pair)
                    crop=pred[16:-16,16:-16]
                    inner=pred[32:-32,32:-32]
                    writer.writerow([scene,name,mode,dx,dy,k,crop.sum(),crop.size,inner.sum(),inner.size])
                    if mode=='real' and k in (0,4):
                        np.savez_compressed(vis/f'{name}.{k}.npz',mask=np.packbits(pred))
            fp.flush()
            if (idx+1)%12==0: print('tiles',idx+1,'/',len(selected),flush=True)
    meta=dict(seed=seed,sanity=sanity,confusion=cm.tolist(),negative_pool=sum(map(len,groups[0].values())),scene_count=len(groups[0]),validation_tiles=sum(len(v) for g in groups for v in g.values()),threshold=.5,device='cpu',threads=2,checkpoint=str(args.checkpoint),repo=str(args.repo),dataset=str(args.dataset),pretrained=str(args.pretrained))
    (out/'protocol.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
if __name__=='__main__':main()
