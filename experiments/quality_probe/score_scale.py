"""Audit matched training inputs and summarize paired full-scene validation results."""
import argparse
from collections import Counter
import random
import sys
from types import SimpleNamespace

from score_resolution import metrics, read, save
from train_scale import ARMS, DESIGN, HERE, RUN, SEEDS, SLOTS, STEPS, VIEWS, settings, sha
import numpy as np


SINGLE = tuple(v for v in VIEWS if v != "clean")
COMPARISONS = (("mixed", "original"), ("detail", "mixed"))


def acquisition_counts(plan):
    # Constant black/white dates trace the exact exchange decisions of the upstream transforms.
    sys.path.insert(0,settings()["repo"])
    import cv2
    from data.transforms import BCDTransforms
    cv2.setNumThreads(1)
    transform, _ = BCDTransforms.get_transform_pipelines(SimpleNamespace(in_width=256,in_height=256))
    pair = np.zeros((256,256,6), dtype=np.uint8)
    pair[:,:,3:] = 255
    label = np.zeros((256,256), dtype=np.uint8)
    exposures = Counter()
    exchanges = 0
    for row in plan:
        random.seed(row["augment_seed"])
        after,_ = transform(pair,label)
        swapped = after[0,0,0].item() > 0
        exchanges += int(swapped)
        slot,ratio = row["low_slot"],row["ratio"]
        if slot:
            old = (slot==1) != swapped
            exposures[f'{"old" if old else "new"}_{ratio}x'] += 1
        else:
            exposures["clean"] += 1
    assert sum(exposures.values()) == STEPS and 0 < exchanges < STEPS
    return dict(random_exchanges=exchanges, mixed_physical_date_counts=dict(exposures))


def audit_training(seed):
    root = RUN / str(seed)
    plan = read(root / "schedule.json")
    assert len(plan) == len({r["tile"] for r in plan}) == STEPS
    assert Counter((r["low_slot"], r["ratio"]) for r in plan) == dict(zip(SLOTS, (500, 125, 125, 125, 125)))
    prior = None
    initial_hashes = set()
    losses = {}
    for arm in ARMS:
        directory = root / arm
        protocol, complete = read(directory / "protocol.json"), read(directory / "complete.json")
        assert protocol["seed"] == seed and protocol["arm"] == arm
        assert protocol["design_sha256"] == sha(RUN / "design.json")
        assert protocol["schedule_sha256"] == sha(root / "schedule.json")
        initial_hashes.add(protocol["initial_sha256"])
        assert complete["steps"] == STEPS and sha(directory / "final.pth") == complete["sha256"]
        history = read(directory / "history.json")
        assert len(history) == STEPS and np.isfinite([r[0] for r in history]).all()
        inputs = [r[1] for r in history]
        if prior is not None:
            assert inputs == prior, "Training augmentation or tile order differed across arms"
        prior = inputs
        losses[arm] = np.asarray([r[0] for r in history])
    first_mixed = next(i for i,r in enumerate(plan) if r["ratio"] != 1)
    assert np.allclose(losses["mixed"][:first_mixed+1], losses["detail"][:first_mixed+1], atol=1e-5, rtol=0)
    assert len(initial_hashes) == 1
    return dict(schedule_sha256=sha(root / "schedule.json"), initial_sha256=initial_hashes.pop(),
                identical_augmented_inputs=STEPS, **acquisition_counts(plan))


def read_model(seed, arm):
    directory = RUN / str(seed) / arm
    protocol = read(directory / "val" / "protocol.json")
    assert protocol["split"] == "val" and protocol["input_order"] == "chronological"
    assert protocol["checkpoint_sha256"] == read(directory / "complete.json")["sha256"]
    views = tuple(protocol["views"])
    assert views == tuple(VIEWS) + (("both_2x", "both_4x") if arm == "mixed" else ())
    counts, regions = [], []
    for sid in range(1,65):
        filename = f"scene_{sid:03d}.json"
        row = read(directory / "val" / filename)
        previous = read(HERE / "resolution_trial" / "initial" / "val" / filename)
        assert row["tiles"] == previous["tiles"] == [f"val_{sid}_r{r}_c{c}.png" for r in range(4) for c in range(4)]
        tiles = np.array([row["counts"][v] for v in views], dtype=np.int64)
        assert tiles.shape == (len(views),16,4) and (tiles >= 0).all() and (tiles.sum(axis=-1)==256**2).all()
        prev_positive = np.array(previous["counts"]["clean"], dtype=np.int64)[:,2:].sum(axis=-1)
        assert (tiles[:,:,2:].sum(axis=-1) == prev_positive).all()
        counts.append(tiles)
        stats = np.array([[row["components"][v][k] for k in ("small_hits","small_gt","hits","gt","predicted")] for v in views])
        ref = previous["components"]["clean"]
        assert (stats[:,1] == ref["small_gt"]).all() and (stats[:,3] == ref["gt"]).all()
        assert (stats[:,0] <= stats[:,1]).all() and (stats[:,2] <= stats[:,3]).all()
        regions.append(stats)
    return views, np.stack(counts), np.stack(regions)


def summarize_model(seed, arm, weights):
    views, counts, regions = read_model(seed,arm)
    # scene x view x tile x {TN,FP,FN,TP}
    scene_counts = counts.sum(axis=2)
    by_scene = weights @ scene_counts.reshape(64,-1)
    sampled = metrics(by_scene.reshape(-1,len(views),4))
    pixel = metrics(scene_counts.sum(axis=0))
    small_hits = weights @ regions[:,:,0]
    small_gt = weights @ regions[:,:,1]
    sampled["small_recall"] = 100 * small_hits / small_gt
    empty_tiles = counts[:,0,:,2:].sum(axis=-1)==0
    empty_scenes = empty_tiles.all(axis=-1)
    empty_fps = (counts[:,:,:,1] * empty_tiles[:,None,:]).sum(axis=2)
    empty_alarm = ((counts[:,:,:,1] > 0) & empty_tiles[:,None,:]).sum(axis=2)
    total_pixels = int(empty_tiles.sum()) * 256**2
    sampled["empty_fp_per_million"] = 1e6 * (weights @ empty_fps) / (256**2 * (weights @ empty_tiles.sum(axis=1))[:,None])
    totals = {}
    for i,view in enumerate(views):
        hits,gt,all_hits,all_gt,predicted = map(int, regions[:,i].sum(axis=0))
        fp_n = int(empty_fps[:,i].sum())
        totals[view] = {key:float(values[i]) for key,values in pixel.items()}
        totals[view].update(small_hits=hits, small_gt=gt, small_recall=100*hits/gt,
                            region_hits=all_hits, region_gt=all_gt, region_predictions=predicted,
                            empty_tiles=int(empty_tiles.sum()), empty_alarm_tiles=int(empty_alarm[:,i].sum()),
                            empty_tile_fp_pixels=fp_n, empty_fp_per_million=1e6*fp_n/total_pixels,
                            empty_scenes=int(empty_scenes.sum()),
                            empty_scene_fp_pixels=int(scene_counts[empty_scenes,i,1].sum()))
    return totals, {v:{k:t[:,i] for k,t in sampled.items()} for i,v in enumerate(views)}


def contrast(points, draws):
    return dict(per_seed=list(map(float,points)), mean=float(np.mean(points)),
                scene_ci95=np.percentile(np.mean(draws,axis=0),[2.5,97.5]).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    seeds = parser.parse_args().seeds
    assert len(set(seeds)) == len(seeds)
    assert read(RUN / "design.json") == DESIGN
    checks = {str(seed):audit_training(seed) for seed in seeds}
    assert len({c["initial_sha256"] for c in checks.values()})==1
    assert len({c["schedule_sha256"] for c in checks.values()})==len(seeds)
    weights = np.random.default_rng(1701).multinomial(64,[1/64]*64,10000)
    scores, samples = {}, {}
    for seed in seeds:
        for arm in ARMS:
            key = f"{seed}/{arm}"
            scores[key], samples[key] = summarize_model(seed,arm,weights)
    means = {}
    for arm in ARMS:
        runs = [scores[f"{s}/{arm}"] for s in seeds]
        means[arm] = {v:{k:float(np.mean([r[v][k] for r in runs])) for k in runs[0][v]}
                      for v in runs[0]}
    differences = {}
    for candidate, baseline in COMPARISONS:
        name = f"{candidate}_minus_{baseline}"
        source = [(f"{s}/{candidate}",f"{s}/{baseline}") for s in seeds]
        group = {}
        for v in VIEWS:
            group[v] = {}
            for k in ("F1","IoU","Recall","Precision","small_recall","empty_fp_per_million"):
                group[v][k] = contrast([scores[a][v][k]-scores[b][v][k] for a,b in source],
                                       [samples[a][v][k]-samples[b][v][k] for a,b in source])
        group["mean_four_F1"] = contrast([np.mean([scores[a][v]["F1"]-scores[b][v]["F1"] for v in SINGLE]) for a,b in source],
                                          [np.mean([samples[a][v]["F1"]-samples[b][v]["F1"] for v in SINGLE],axis=0) for a,b in source])
        differences[name] = group
    harmonized = {}
    for v in SINGLE:
        both = f"both_{v[-2:]}"
        runs = [f"{s}/mixed" for s in seeds]
        harmonized[v] = contrast([scores[k][both]["F1"]-scores[k][v]["F1"] for k in runs],
                                 [samples[k][both]["F1"]-samples[k][v]["F1"] for k in runs])
    result = dict(split="val", scenes=64, tiles=1024, seeds=seeds, design=DESIGN, training=checks,
                  scores=scores, means=means, contrasts=differences, both_low_minus_single_F1=harmonized,
                  new_parameters=read(RUN/str(seeds[0])/"detail"/"complete.json")["new_parameters"])
    name = "summary.json" if list(seeds) == list(SEEDS) else "summary_"+"_".join(map(str,seeds))+".json"
    save(RUN/name,result)
    for arm in ARMS:
        print(arm, {v:round(row["F1"],2) for v,row in means[arm].items()})
    for name,row in differences.items():
        print(name,row["mean_four_F1"])


if __name__=="__main__":
    main()
