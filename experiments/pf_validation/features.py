"""Observe stage-2 Change3D feature drift on fixed validation image pairs, using CPU only."""
import argparse
import csv
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

os.environ.update(CUDA_VISIBLE_DEVICES="-1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
HERE = Path(__file__).resolve().parent
FULL = HERE.parent / "full_shift"
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

SEED = 20261123
STAGE = 1
MARGIN = 16
CORE = np.s_[MARGIN:-MARGIN, MARGIN:-MARGIN]


def rgb(path):
    with Image.open(path) as im:
        pixels = np.array(im.convert("RGB"))
    return torch.from_numpy(pixels).permute(2,0,1)[None].float().div(255.).sub(.5).div(.5)


def choose_tiles():
    rows = defaultdict(dict)
    with (FULL / "counts.csv").open(encoding="utf8") as fh:
        for r in csv.DictReader(fh):
            rows[r["tile"]][int(r["shift"])] = r
    strata = {"changed": defaultdict(list), "nochange": defaultdict(list)}
    for tile in sorted(rows):
        record = rows[tile][0]
        if int(record["tp"]) + int(record["fn"]) > 0:
            strata["changed"][record["scene"]].append(tile)
        elif record["changed"] == "0":
            strata["nochange"][record["scene"]].append(tile)
    rng = random.Random(SEED)
    selected = []
    for group, target in (("changed", 24), ("nochange", 12)):
        for scene in rng.sample(sorted(strata[group]), target):
            tile = rng.choice(strata[group][scene])
            selected.append((group, tile, rows[tile]))
    return selected


def prior_f1(row):
    tp, fp, fn = (int(row[k]) for k in ("tp", "fp", "fn"))
    den = 2 * tp + fp + fn
    return 200 * tp / den if den else None


def choose_cases(sample):
    changed = [(n, prior_f1(rows[4]) - prior_f1(rows[0])) for group, n, rows in sample if group == "changed"]
    ranked = sorted(changed, key=lambda pair: (pair[1], pair[0]))
    drop = ranked[round(.10 * (len(ranked)-1))][0]
    stable = min((item for item in ranked if item[0] != drop), key=lambda pair: (abs(pair[1]), pair[0]))[0]
    blank = next(n for group, n, _ in sample if group == "nochange")
    return {drop: "drop", stable: "stable", blank: "nochange"}


def forward(model, first, second):
    features = [f[0] for f in model.encoder(first, second)]
    prediction = model.decoder(features)[0, 0].cpu().numpy() > .5
    return features[STAGE], prediction[CORE]


def mean_at(values, mask):
    return float(values[mask].mean()) if mask.any() else None


def delta_or_null(a, b):
    return a-b if a is not None and b is not None else None


def drift_stats(drift, gt, original, shifted):
    new_fp = ~original & shifted & ~gt
    new_fn = original & ~shifted & gt
    new_error = new_fp | new_fn
    stable = (original == gt) & (shifted == gt)
    groups = {"new_error": new_error, "stable_correct": stable, "new_fp": new_fp,
              "stable_tn": stable & ~gt, "new_fn": new_fn, "stable_tp": stable & gt}
    row = {}
    for name, mask in groups.items():
        row[name+"_pixels"] = int(mask.sum())
        row[name+"_mean"] = mean_at(drift, mask)
    for key, error, control in (("contrast", "new_error", "stable_correct"),
                                ("fp_contrast", "new_fp", "stable_tn"),
                                ("fn_contrast", "new_fn", "stable_tp")):
        row[key] = delta_or_null(row[error+"_mean"], row[control+"_mean"])
    return row, new_fp, new_fn


def as_rgb(tensor):
    return tensor[0].permute(1, 2, 0).add(1).mul(127.5).round().clamp(0, 255).byte().numpy()[CORE].copy()


def draw_case(path, views, ceiling):
    first, second, shifted, gt, drift, new_fp, new_fn = views
    # The same linear scale is applied to all examples, with clipping at pooled P95.
    scale = np.minimum(drift / max(ceiling, 1e-12), 1)
    palette = np.array([[20,23,49], [69,51,113], [161,54,104], [231,106,57], [255,218,99]])
    anchors = np.linspace(0, 1, len(palette))
    heat = np.stack([np.interp(scale, anchors, palette[:,i]) for i in range(3)], axis=-1).astype("uint8")
    error = (first * .55).astype("uint8")
    error[new_fp] = [248, 138, 55]
    error[new_fn] = [75, 160, 255]
    mask = np.repeat((gt.astype("uint8")*255)[:,:,None],3,axis=2)
    combined = np.concatenate([first,second,shifted,mask,heat,error],axis=1)
    h,w = gt.shape
    panel = Image.new("RGB", (w*6,h+24), "white")
    draw = ImageDraw.Draw(panel)
    for i,title in enumerate(("T1","T2 original","T2 shifted","Ground truth","Feature drift","New FP / FN")):
        draw.text((w*i+5,5),title,fill="black")
    panel.paste(Image.fromarray(combined), (0,24))
    panel.save(path)


def aggregate(records):
    out = {"tiles": len(records), "scenes":len({r["scene"] for r in records}),
           "new_error_pixels":sum(r["new_error_pixels"] for r in records)}
    for field in ("contrast","fp_contrast","fn_contrast"):
        vals = [r[field] for r in records if r[field] is not None]
        out[field] = dict(eligible_tiles=len(vals),above_zero=sum(v>0 for v in vals),
                          median=float(np.median(vals)) if vals else None)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE/"run")
    parser.add_argument("--stable-example", action="store_true")
    args=parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    settings = json.loads((FULL/"protocol.json").read_text(encoding="utf8"))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0,settings["repo"])
    from model.trainer import Trainer
    cfg=SimpleNamespace(dataset="LEVIR-CD",num_perception_frame=1,num_class=1,in_height=256,
                        in_width=256,device="cpu",pretrained=settings["backbone"])
    model = Trainer(cfg).cpu().float()
    model.load_state_dict(torch.load(settings["checkpoint"],map_location="cpu"),strict=True)
    model.eval()
    data = Path(settings["dataset"])/"val"
    sample = choose_tiles()
    cases = choose_cases(sample)
    if args.stable_example:
        # Illustrative supplement. Exclude undefined/near-empty and floor-zero F1 examples.
        pool=[e for e in sample if e[0]=="changed" and int(e[2][0]["tp"])+int(e[2][0]["fn"])>=100
              and min(prior_f1(e[2][0]),prior_f1(e[2][4]))>=50]
        selected=min(pool,key=lambda e:(abs(prior_f1(e[2][4])-prior_f1(e[2][0])),e[1]))
        sample=[selected]
        cases={selected[1]:"stable_detected"}
    records, pooled_cells, case_views, case_info = [], [], {}, {}
    with torch.inference_mode():
        for group,tile,pair in sample:
            a,b = rgb(data/"t1"/tile),rgb(data/"t2"/tile)
            dx,dy = 4*int(pair[4]["dx"]),4*int(pair[4]["dy"])
            padded = F.pad(b,(4,4,4,4),mode="reflect")
            shifted = padded[:,:,4-dy:260-dy,4-dx:260-dx]
            f0,p0 = forward(model,a,padded[:,:,4:260,4:260])
            f4,p4 = forward(model,a,shifted)
            with Image.open(data/"label"/tile) as im:
                gt = (np.array(im.convert("L"))>0)[CORE]
            mismatch = 0
            for k,pred in ((0,p0),(4,p4)):
                expected = [int(pair[k][z]) for z in ("tn","fp","fn","tp")]
                actual = np.bincount((gt*2+pred).ravel(),minlength=4)
                mismatch = max(mismatch, int(np.max(np.abs(actual-expected))))
            native = ((f0-f4).square().mean(dim=1,keepdim=True)).sqrt()
            height,width = native.shape[-2:]
            if 256%height or 256%width or MARGIN%(256//height) or MARGIN%(256//width):
                raise ValueError(f"Unexpected spatial feature size {(height,width)}")
            hy,hx = MARGIN//(256//height),MARGIN//(256//width)
            core_native = native[0,0,hy:-hy,hx:-hx].numpy()
            pooled_cells.append(core_native.ravel().copy())
            drift = F.interpolate(native,size=(256,256),mode="nearest")[0,0].numpy()[CORE]
            measurements,new_fp,new_fn = drift_stats(drift,gt,p0,p4)
            # Match the proposed training objective as well as the raw feature heat map.
            clean_direction=F.normalize(f0,dim=1,eps=1e-8)
            moved_direction=F.normalize(f4,dim=1,eps=1e-8)
            unit_distance=0.5*(clean_direction-moved_direction).square().sum(dim=1,keepdim=True)
            unit_drift=F.interpolate(unit_distance,size=(256,256),mode="nearest")[0,0].numpy()[CORE]
            unit_stats,_,_=drift_stats(unit_drift,gt,p0,p4)
            for field in ("contrast","fp_contrast","fn_contrast"):
                measurements["unit_"+field]=unit_stats[field]
            f1_0,f1_4 = prior_f1(pair[0]),prior_f1(pair[4])
            row = dict(tile=tile,scene=pair[0]["scene"],group=group,dx=dx,dy=dy,
                       baseline_f1=f1_0,shift_f1=f1_4,delta_f1=delta_or_null(f1_4,f1_0),
                       original_change_pixels=int(gt.sum()),feature_mean=float(drift.mean()),
                       max_count_disagreement=mismatch,**measurements)
            records.append(row)
            if tile in cases:
                key = cases[tile]
                case_views[key] = (as_rgb(a),as_rgb(b),as_rgb(shifted),gt,drift.copy(),new_fp,new_fn)
                case_info[key] = {"tile":tile,"png":f"case_{key}.png","delta_f1":row["delta_f1"],
                                  "dx":dx,"dy":dy,"new_fp":row["new_fp_pixels"],"new_fn":row["new_fn_pixels"]}
            print(f"feature {len(records)}/{len(sample)}",flush=True)
    if args.stable_example:
        ceiling=json.loads((out/"feature_summary.json").read_text(encoding="utf8"))["display_clip_p95"]
        info=case_info["stable_detected"]
        draw_case(out/info["png"],case_views["stable_detected"],ceiling)
        info.update(baseline_f1=records[0]["baseline_f1"],shift_f1=records[0]["shift_f1"],
                    original_change_pixels=records[0]["original_change_pixels"],
                    max_count_disagreement=records[0]["max_count_disagreement"])
        (out/"supplement.json").write_text(json.dumps(info,indent=2),encoding="utf8")
        return
    ceiling = float(np.percentile(np.concatenate(pooled_cells),95))
    for case,views in case_views.items():
        draw_case(out/case_info[case]["png"],views,ceiling)
    with (out/"feature_tiles.csv").open("w",encoding="utf8",newline="") as fh:
        writer=csv.DictWriter(fh,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    summary = dict(seed=SEED,checkpoint_sha256=settings["checkpoint_sha256"],stage_index=STAGE,
                   grid_shape=[height,width],feature_channels=f0.shape[1],margin=MARGIN,device="cpu",threads=1,
                   selection="One tile per source scene within each group; scenes may overlap across groups; seeded selection independent of model error.",
                   metric="Channel root mean square difference in centered-stage features at fixed reference coordinates; nearest input-grid expansion, crop margin 16.",
                   contrast_definition="Per tile, mean feature drift at pixels newly wrong under shift minus mean drift at pixels correct under both conditions. FP/FN contrasts use stable TN/TP respectively. No supporting pixels yields null.",
                   interpretation="Descriptive spatial association only. Feature cells cover several pixels and model receptive fields cross boundaries. Tiles were previously evaluated; no independent test or causal inference.",
                   display_clip_p95=ceiling,cases=case_info,
                   case_selection="Among selected changed tiles choose P10 delta F1 and smallest absolute delta F1; first seeded no-change tile.",
                   by_group={g:aggregate([r for r in records if r["group"]==g]) for g in ("changed","nochange")},
                   max_count_disagreement=max(r["max_count_disagreement"] for r in records))
    summary["normalized_by_group"]={}
    for group in ("changed","nochange"):
        group_rows=[r for r in records if r["group"]==group]
        fields={}
        for key in ("contrast","fp_contrast","fn_contrast"):
            values=[r["unit_"+key] for r in group_rows if r["unit_"+key] is not None]
            fields[key]=dict(eligible=len(values),above_zero=sum(v>0 for v in values),
                             median=float(np.median(values)) if values else None)
        summary["normalized_by_group"][group]=fields
    (out/"feature_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf8")


if __name__=="__main__":
    main()
