"""Paired CPU evaluation of the existing Change3D LEVIR-CD validation checkpoint."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
import csv
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "shift_probe" / "run"
FIELDS = "scene tile changed pilot dx dy shift tn fp fn tp tn_full fp_full fn_full tp_full".split()
DIRECTIONS = [(1,0),(-1,0),(0,1),(0,-1)]
SEED = 20261121


def rgb(path):
    with Image.open(path) as image:
        arr = np.array(image.convert("RGB"))
    assert arr.shape==(256,256,3)
    return torch.from_numpy(arr).permute(2,0,1)[None].float().div(255.).sub(.5).div(.5)


def plan(data):
    grouped = defaultdict(list)
    files = sorted(path.name for path in (data/"label").glob("*.png"))
    assert len(files)==1024
    for folder in ("t1","t2"):
        assert set(files)=={p.name for p in (data/folder).glob("*.png")}
    for name in files:
        grouped[name.rsplit("_",2)[0]].append(name)
    prior_dirs = {}
    for filename in ("tiles.csv","positive.csv"):
        with (PRIOR/filename).open() as fp:
            for row in csv.DictReader(fp):
                if row.get("mode","real")=="real" and row["shift"]=="4":
                    prior_dirs[row["tile"]]=(int(row["dx_unit"]),int(row["dy_unit"]))
    assert len(prior_dirs)==147 and set(prior_dirs)<=set(files)
    rng = random.Random(SEED)
    directions = dict(prior_dirs)
    for names in grouped.values():
        assert len(names)==16
        used=Counter(prior_dirs[n] for n in names if n in prior_dirs)
        remaining=[d for d in DIRECTIONS for _ in range(4-used[d])]
        fresh=[n for n in names if n not in prior_dirs]
        assert len(remaining)==len(fresh)
        rng.shuffle(remaining)
        directions.update(zip(fresh,remaining))
    return grouped, prior_dirs, directions


def main():
    if os.name=="nt":
        import ctypes
        from ctypes import wintypes
        kernel32=ctypes.WinDLL("kernel32",use_last_error=True)
        kernel32.GetCurrentProcess.restype=wintypes.HANDLE
        kernel32.SetPriorityClass.argtypes=(wintypes.HANDLE,wintypes.DWORD)
        if not kernel32.SetPriorityClass(kernel32.GetCurrentProcess(),0x4000):
            raise OSError("Could not set below-normal priority")
    settings=json.loads((PRIOR/"protocol.json").read_text(encoding="utf-8"))
    data=Path(settings["dataset"])/"val"
    grouped, prior, directions=plan(data)
    sys.path.insert(0,settings["repo"])
    from model.trainer import Trainer
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cfg=SimpleNamespace(dataset="LEVIR-CD",num_perception_frame=1,num_class=1,
                        in_height=256,in_width=256,device="cpu",pretrained=settings["pretrained"])
    model=Trainer(cfg).cpu().float()
    model.load_state_dict(torch.load(settings["checkpoint"],map_location="cpu"),strict=True)
    model.eval()
    signature = hashlib.sha256()
    for name in sorted(directions):
        signature.update(f"{name} {directions[name]} {int(name in prior)}\n".encode())
    meta=dict(dataset=str(data.parent),split="val",checkpoint=settings["checkpoint"],backbone=settings["pretrained"],
              checkpoint_sha256=hashlib.sha256(Path(settings["checkpoint"]).read_bytes()).hexdigest(),
              plan_sha256=signature.hexdigest(),seed=SEED,crop_margin=16,threshold=0.5,shift_pixels=4,
              device="cpu",threads=2,scenes=len(grouped),tiles=sum(map(len,grouped.values())),
              prior_tiles=len(prior),direction_assignment="four tiles per cardinal direction per original scene; retain pilot directions",
              torch_version=str(torch.__version__),repo=settings["repo"])
    protocol=ROOT/"protocol.json"
    if protocol.exists():
        assert json.loads(protocol.read_text(encoding="utf8"))==meta, "Existing protocol differs"
    else:
        protocol.write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding="utf8")
    pieces=ROOT/"scenes"
    pieces.mkdir(exist_ok=True)
    started=time.monotonic()
    ordered=sorted(grouped,key=lambda s:int(s.rsplit("_",1)[1]))
    with torch.inference_mode():
        for i,scene in enumerate(ordered):
            final=pieces/(scene+".csv")
            if final.exists():
                continue
            temp=final.with_suffix(".tmp")
            with temp.open("w",newline="",encoding="utf8") as stream:
                writer=csv.writer(stream)
                writer.writerow(FIELDS)
                for name in grouped[scene]:
                    dx,dy=directions[name]
                    a,b=rgb(data/"t1"/name),rgb(data/"t2"/name)
                    with Image.open(data/"label"/name) as im:
                        gt=np.array(im.convert("L"))>0
                    assert gt.shape==(256,256)
                    changed=int(gt.any())
                    pad=F.pad(b,(4,4,4,4),mode="reflect")
                    for k in (0,4):
                        x,y=4-k*dx,4-k*dy
                        pred=model.update_bcd(a,pad[:,:,y:y+256,x:x+256])[0,0].numpy()>.5
                        codes=gt*2+pred
                        cm=np.bincount(codes[16:-16,16:-16].ravel(),minlength=4)
                        full=np.bincount(codes.ravel(),minlength=4)
                        writer.writerow([scene,name,changed,int(name in prior),dx,dy,k,*cm,*full])
            temp.replace(final)
            if i%4==0 or i==len(ordered)-1:
                print(f"{i+1}/{len(ordered)} scenes | {(i+1)*16} tiles | {time.monotonic()-started:.0f}s",flush=True)
    temp=ROOT/"counts.tmp"
    with temp.open("w",newline="",encoding="utf8") as output:
        writer=csv.DictWriter(output,fieldnames=FIELDS)
        writer.writeheader()
        for scene in ordered:
            with (pieces/(scene+".csv")).open(encoding="utf8") as stream:
                rows=list(csv.DictReader(stream))
            assert {(r["tile"],r["shift"]) for r in rows}=={(n,k) for n in grouped[scene] for k in ("0","4")} and len(rows)==32
            writer.writerows(rows)
    temp.replace(ROOT/"counts.csv")
    print("Complete",flush=True)

if __name__=="__main__":
    main()
