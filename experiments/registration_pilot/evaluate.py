"""Evaluate blind phase-correlation correction before a frozen Change3D model."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import cv2
import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "bc_trial"
sys.path.insert(0, str(BASE))
from evaluate import CONFUSION, MARGIN, FULL, plan_from_counts, validation_rows, sha256, write_json
from report import scores

MIN_RESPONSE = .20
MAX_SHIFT = 8


def translate(image, dx, dy):
    if not dx and not dy:
        return image
    transform = np.float32([[1, 0, dx], [0, 1, dy]])
    h, w = image.shape[:2]
    return cv2.warpAffine(image, transform, (w, h), flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_REFLECT_101)


def correct(first, current_second, window):
    """This only sees two images at inference, without labels or perturbation metadata."""
    def gray(image):
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    estimate, response = cv2.phaseCorrelate(gray(first), gray(current_second), window)
    finite = bool(np.isfinite((*estimate, response)).all())
    x, y = np.rint(estimate).astype(int).tolist() if finite else (None, None)
    accept = finite and response >= MIN_RESPONSE and max(abs(x), abs(y)) <= MAX_SHIFT
    dx, dy = (-x, -y) if accept else (0, 0)
    return translate(current_second, dx, dy), dict(
        estimated_x=estimate[0], estimated_y=estimate[1], rounded_x=x, rounded_y=y,
        response=response, accepted=int(accept), correction_x=dx, correction_y=dy)


def as_tensor(image, device):
    return torch.from_numpy(image).permute(2, 0, 1)[None].to(
        device=device, dtype=torch.float32).div_(255.).sub_(.5).div_(.5)


def summarize(rows):
    scenes = sorted({r["scene"] for r in rows})
    assert len(scenes) == 64 and len(rows) == 2048
    scene_index = {s: i for i,s in enumerate(scenes)}
    counts = np.zeros((len(scenes), 2, 2, 4), dtype=np.int64)
    for r in rows:
        for i, group in enumerate(("before", "after")):
            counts[scene_index[r["scene"]], r["shift"]//4, i] += [r[group+"_"+k] for k in CONFUSION]
    rng = np.random.default_rng(20261123)
    w = rng.multinomial(len(scenes), np.full(len(scenes), 1/len(scenes)), size=10000)
    boot = scores((w @ counts.reshape(len(scenes),-1)).reshape(-1,2,2,4))
    pt = scores(counts.sum(axis=0))
    result = {}
    for i, shift in enumerate((0, 4)):
        subset = [r for r in rows if r["shift"]==shift]
        assert len(subset)==1024
        metrics = {}
        for k in ("f1","iou","precision","recall"):
            a,b = pt[k][i].tolist()
            diff = boot[k][:, i, 1]-boot[k][:, i, 0]
            assert np.isfinite(diff).all()
            metrics[k] = {"before":a, "after":b, "gain_pp":b-a,
                          "ci95_pp":np.percentile(diff, (2.5,97.5)).tolist()}
        result[str(shift)] = dict(
            tiles=len(subset), accepted=sum(r["accepted"] for r in subset),
            rejected=sum(1-r["accepted"] for r in subset),
            nonzero_correction=sum((r["correction_x"],r["correction_y"])!=(0,0) for r in subset),
            correction_cancels_injected_translation=sum(
                (r["correction_x"],r["correction_y"])==(-r["injected_x"],-r["injected_y"]) for r in subset),
            baseline_counts=counts[:,i,0].sum(axis=0).tolist(), corrected_counts=counts[:,i,1].sum(axis=0).tolist(),
            metrics=metrics)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    args=parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    protocol=json.loads((FULL/"protocol.json").read_text(encoding="utf8"))
    arm=BASE/"run"/"C"
    checkpoint=arm/"final.pth"
    manifest=json.loads((arm/"eval_protocol.json").read_text(encoding="utf8"))
    source=Path(protocol["repo"])
    assert sha256(checkpoint)==manifest["weight_sha256"]
    assert sha256(source/"model"/"trainer.py")==manifest["architecture_sha256"]
    assert sha256(FULL/"counts.csv")==manifest["geometry_sha256"]
    assert args.device==manifest["device"] and str(torch.__version__)==manifest["torch_version"]
    data=Path(protocol["dataset"])/"val"
    plan=plan_from_counts(FULL/"counts.csv")
    reference={(r["tile"],int(r["shift"])):r for r in validation_rows(arm/"validation.csv",plan)}
    sys.path.insert(0,str(source))
    from model.trainer import Trainer
    cfg=SimpleNamespace(dataset="LEVIR-CD",num_perception_frame=1,num_class=1,in_height=256,in_width=256,
                        device=args.device,pretrained=protocol["backbone"])
    model=Trainer(cfg).cpu().float()
    model.load_state_dict(torch.load(checkpoint,map_location="cpu"),strict=True)
    model=model.to(args.device).eval()
    window=cv2.createHanningWindow((256,256),cv2.CV_32F)
    rows=[]
    with torch.inference_mode():
        for scene_id, scene in enumerate(sorted(plan), start=1):
            for tile,(changed,dx,dy,gt_count) in sorted(plan[scene].items()):
                def read(folder, mode):
                    with Image.open(data/folder/tile) as im:
                        return np.array(im.convert(mode))
                first,second = read("t1","RGB"), read("t2","RGB")
                target=read("label","L")>0
                gt=target[MARGIN:-MARGIN, MARGIN:-MARGIN]
                assert int(target.any())==changed and int(gt.sum())==gt_count
                a=as_tensor(first,args.device)
                for shift in (0,4):
                    sent=translate(second,dx*shift,dy*shift)
                    fixed, diagnostic=correct(first,sent,window)
                    p=model.update_bcd(a, as_tensor(fixed,args.device))[0,0,MARGIN:-MARGIN,MARGIN:-MARGIN]
                    pred=(p>.5).cpu().numpy()
                    corrected=np.bincount((gt*2+pred).ravel(),minlength=4).tolist()
                    initial=[int(reference[(tile,shift)][k]) for k in CONFUSION]
                    if not diagnostic["correction_x"] and not diagnostic["correction_y"] and initial!=corrected:
                        raise ValueError(f"Unmodified case at {tile}, {shift} differs: {initial} vs {corrected}")
                    rows.append(dict(scene=scene,tile=tile,changed=changed,shift=shift,injected_x=dx*shift,
                                     injected_y=dy*shift,**diagnostic,
                                     **{"before_"+k:v for k,v in zip(CONFUSION,initial)},
                                     **{"after_"+k:v for k,v in zip(CONFUSION,corrected)}))
            if scene_id%8==0 or scene_id==1:
                print(f"{scene_id}/64 scenes",flush=True)
    summary = dict(method="Blind OpenCV phaseCorrelate on uint8 RGB to gray to float32; 256x256 Hann; rint; inverse integer translation; reflect101",
                   min_response=MIN_RESPONSE,max_rounded_axis_shift=MAX_SHIFT,device=args.device,
                   torch_version=str(torch.__version__),opencv_version=cv2.__version__,weight_sha256=sha256(checkpoint),
                   baseline_csv_sha256=sha256(arm/"validation.csv"),geometry_sha256=sha256(FULL/"counts.csv"),
                   split="val",scene_count=len(plan),center_margin=MARGIN,threshold=.5,
                   bootstrap="paired original scenes; 10000 percentile bootstrap draws; seed 20261123",
                   conditions=summarize(rows))
    tmp=HERE/"per_tile.csv.tmp"
    with tmp.open("w",encoding="utf8",newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(HERE/"per_tile.csv")
    write_json(HERE/"summary.json",summary)
    print(json.dumps(summary["conditions"],indent=2),flush=True)


if __name__=="__main__":
    main()
