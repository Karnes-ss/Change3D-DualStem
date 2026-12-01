"""Audit stored tile counts and estimate paired, scene-level uncertainty without a GPU."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE / "resolution_trial"
VIEWS = ("clean", "low_t2", "low_t1", "both_2x", "low_t2_4x")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    tmp.replace(path)


def metrics(counts):
    _, fp, fn, tp = np.moveaxis(counts, -1, 0)
    return {"F1": 200*tp/(2.*tp+fp+fn), "IoU": 100*tp/(tp+fp+fn),
            "Recall": 100*tp/(tp+fn), "Precision": 100*tp/(tp+fp)}


def read_counts(directory, split):
    n = {"val":64, "test":128}[split]
    files = sorted((directory /split).glob("scene_*.json"))
    assert len(files) == n
    protocol = read(directory /split/"protocol.json")
    assert tuple(protocol["views"]) == VIEWS and protocol["threshold"] == .5
    all_counts = []
    objects = {}
    for sid, path in enumerate(files, 1):
        record = read(path)
        assert record["tiles"] == [f"{split}_{sid}_r{r}_c{c}.png" for r in range(4) for c in range(4)]
        data = np.array([record["counts"][v] for v in VIEWS], dtype=np.int64)
        assert data.shape == (len(VIEWS), 16, 4) and data.min() >= 0
        assert (data.sum(axis=-1) == 256**2).all()
        positives = data[:,:,2] + data[:,:,3]
        assert (positives == positives[0]).all()
        all_counts.append(data)
        for v, row in record["components"].items():
            total = objects.setdefault(v, dict.fromkeys(row, 0))
            for key in row:
                total[key] += row[key]
    for row in objects.values():
        row["small_recall_percent"] = 100 * row["small_hits"] / row["small_gt"]
        row["object_recall_percent"] = 100 * row["hits"] / row["gt"]
    return np.stack(all_counts), objects


def check_training(seed):
    directory = RUN / str(seed)
    plan = read(directory / "schedule.json")
    digest = hashlib.sha256((directory / "schedule.json").read_bytes()).hexdigest()
    assert len(plan)==len({x["tile"] for x in plan})==1000
    expected = {"clean":500, "low_t1":250, "low_t2":250}
    assert {k:sum(x["view"]==k for x in plan) for k in expected} == expected
    protocols = [read(directory / a / "protocol.json") for a in ("augmentation","perception")]
    assert {p["schedule_sha256"] for p in protocols} == {digest}
    assert {k:v for k,v in protocols[0].items() if k!="arm"} == {k:v for k,v in protocols[1].items() if k!="arm"}
    losses = [np.asarray(read(directory / a / "losses.json")["rows"]) for a in ("augmentation","perception")]
    assert all(arr.shape==(1000,3) and np.isfinite(arr).all() for arr in losses)
    first_low = next(i for i,r in enumerate(plan) if r["view"]!="clean")
    assert np.allclose(losses[0][:first_low+1,0],losses[1][:first_low+1,0],rtol=0,atol=2e-6)
    assert np.allclose(losses[1][:,0]+.1*losses[1][:,1],losses[1][:,2],rtol=0,atol=3e-6)
    assert np.max(abs(losses[0][:,1]))==0 and read(directory/"perception"/"complete.json")["feature_gradient_norm"]>0
    return digest


def audit_prior(initial, split):
    if split != "val":
        return {}
    with (HERE.parent/"full_shift"/"counts.csv").open(encoding="utf-8-sig", newline="") as fh:
        clean = np.array([[int(row[f"{k}_full"]) for k in ("tn","fp","fn","tp")]
                          for row in csv.DictReader(fh) if row["shift"]=="0"]).sum(axis=0)
    assert abs(metrics(initial[:,0].sum(axis=(0,1)))["F1"]-metrics(clean)["F1"]) < .01
    earlier = read(HERE/"result.json")
    check={}
    for key,old_key in (("clean","original"),("low_t2","t2_2x"),("both_2x","both_2x")):
        rows=[]
        for sid,names in earlier["plan"].items():
            for name in names:
                rc=Path(name).stem.split("_")[-2:]
                index=4*int(rc[0][1:])+int(rc[1][1:])
                rows.append(initial[int(sid)-1,VIEWS.index(key),index])
        observed=float(metrics(np.sum(rows,axis=0))["F1"])
        previous=(read(HERE/"controls.json") if key=="both_2x" else earlier)["scores_percent"]["F1"][old_key]
        assert abs(observed-previous)<.01
        check[key]={"current_F1":observed,"earlier_F1":previous}
    return check


def summarize(split, seeds, use_clean_control):
    models={"initial":RUN/"initial"}
    for seed in seeds:
        for arm in ("augmentation","perception") + (("clean_only",) if use_clean_control else ()):
            models[f"{seed}/{arm}"]=RUN/str(seed)/arm
    schedule_digests={seed:check_training(seed) for seed in seeds}
    assert len(set(schedule_digests.values())) == len(seeds)
    weights=None
    initial_positives=None
    scores, components, boot, audited = {}, {}, {}, {}
    for label, directory in models.items():
        counts, obj = read_counts(directory,split)
        positives=counts[:,0,:,2]+counts[:,0,:,3]
        if label=="initial":
            initial_positives=positives
            audited=audit_prior(counts,split)
            n=len(counts)
            weights=np.random.default_rng(1701).multinomial(n,[1/n]*n,10000)
        assert np.array_equal(positives,initial_positives)
        assert not components or obj["low_t2"]["small_gt"]==components["initial"]["low_t2"]["small_gt"]
        scene_counts=counts.sum(axis=2)
        total=scene_counts.sum(axis=0)
        scores[label]={view:{metric:float(value) for metric,value in metrics(total[i]).items()}
                       for i,view in enumerate(VIEWS)}
        components[label]=obj
        sampled=(weights@scene_counts.reshape(len(counts),-1)).reshape(-1,len(VIEWS),4)
        f=metrics(sampled)["F1"]
        boot[label]={v:f[:,i] for i,v in enumerate(VIEWS)}
    comparisons={}
    def compare(title, pairs):
        observed=[scores[a][va]["F1"]-scores[b][vb]["F1"] for a,va,b,vb in pairs]
        sampled=np.mean([boot[a][va]-boot[b][vb] for a,va,b,vb in pairs],axis=0)
        comparisons[title]=dict(per_seed_pp=observed,mean_pp=float(np.mean(observed)),
                                paired_scene_ci95_pp=np.percentile(sampled,[2.5,97.5]).tolist())
    for view in VIEWS:
        compare("perception_minus_augmentation/"+view,
                [(f"{s}/perception",view,f"{s}/augmentation",view) for s in seeds])
    compare("perception_low_t2_minus_aug_both_2x",
            [(f"{s}/perception","low_t2",f"{s}/augmentation","both_2x") for s in seeds])
    compare("initial_harmonization",[("initial","both_2x","initial","low_t2")])
    if use_clean_control:
        for v in ("clean","low_t2","low_t1","both_2x","low_t2_4x"):
            compare("augmentation_minus_clean_training/"+v,
                    [(f"{s}/augmentation",v,f"{s}/clean_only",v) for s in seeds])
        compare("augmentation_low_t2_minus_clean_training_both_2x",
                [(f"{s}/augmentation","low_t2",f"{s}/clean_only","both_2x") for s in seeds])
        def gap(data, key, field=None):
            clean, low = data[key]["clean"], data[key]["low_t2"]
            return clean-low if field is None else clean[field]-low[field]
        reductions = []
        boot_reductions = []
        for seed in seeds:
            control, augmented = f"{seed}/clean_only", f"{seed}/augmentation"
            reductions.append(gap(scores,control,"F1") - gap(scores,augmented,"F1"))
            boot_reductions.append(gap(boot,control) - gap(boot,augmented))
        comparisons["augmentation_reduction_in_clean_to_low_t2_F1_drop"] = dict(
            per_seed_pp=reductions, mean_pp=float(np.mean(reductions)),
            paired_scene_ci95_pp=np.percentile(np.mean(boot_reductions,axis=0),[2.5,97.5]).tolist())
    result=dict(split=split,seeds=seeds,scene_count=len(initial_positives),
                tile_count=initial_positives.size,schedule_sha256=schedule_digests,
                earlier_validation_crosscheck=audited,scores=scores,connected_components=components,
                comparisons=comparisons,bootstrap="10,000 paired draws of original scenes; same draws for all seeds; "
                                                "seed-averaged interval reflects sampling scenes")
    suffix="_with_clean" if use_clean_control else ""
    filename=RUN/(split+"_summary_"+"_".join(map(str,seeds))+suffix+".json")
    save(filename,result)
    print(filename,flush=True)
    for label,views in scores.items():
        print(label, {v:round(views[v]["F1"],3) for v in VIEWS})
    print("Primary", comparisons["perception_minus_augmentation/low_t2"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=("val","test"),default="val")
    parser.add_argument("--seeds",type=int,nargs="+",required=True)
    parser.add_argument("--with-clean-control",action="store_true")
    args=parser.parse_args()
    summarize(args.split,args.seeds,args.with_clean_control)
