"""Combine archived forward and measured reversed predictions at the original-scene level."""
import numpy as np

from score_resolution import RUN, metrics, read, save


DEST = RUN / "order_diagnostic"
SEEDS = (20261125, 20261126)
ARMS = ("clean_only", "augmentation")
FORWARD = {"clean_forward":"clean", "early_first":"low_t1", "late_second":"low_t2"}
REVERSE = ("clean_reverse", "early_second", "late_first")
CELLS = (*FORWARD, *REVERSE)
CONTRASTS = {
    "early_minus_late_native": {"early_first":1, "late_second":-1},
    "early_minus_late_reverse": {"early_second":1, "late_first":-1},
    "physical_date_gap": {"early_first":.5, "early_second":.5, "late_first":-.5, "late_second":-.5},
    "input_slot_gap": {"early_first":.5, "late_first":.5, "early_second":-.5, "late_second":-.5},
    "reverse_minus_forward_clean": {"clean_reverse":1, "clean_forward":-1},
    "reverse_minus_forward_same_early_low": {"early_second":1, "early_first":-1},
    "reverse_minus_forward_same_late_low": {"late_first":1, "late_second":-1},
}


def load_scenes(model, reverse):
    assert read(reverse/"protocol.json")["checkpoint_sha256"] == read(model/"val"/"protocol.json")["checkpoint_sha256"]
    rows = []
    for sid in range(1, 65):
        filename = f"scene_{sid:03d}.json"
        native, swapped = read(model/"val"/filename), read(reverse/filename)
        assert swapped["tiles"] == native["tiles"] == [f"val_{sid}_r{r}_c{c}.png" for r in range(4) for c in range(4)]
        counts = [native["counts"][key] for key in FORWARD.values()]
        counts += [swapped["counts"][key] for key in REVERSE]
        counts = np.asarray(counts, dtype=np.int64)
        assert counts.shape == (len(CELLS),16,4) and (counts>=0).all() and (counts.sum(axis=-1)==256**2).all()
        positives = counts[..., 2:].sum(axis=-1)
        assert (positives == positives[0]).all()
        rows.append(counts.sum(axis=1))
    return np.stack(rows)


def interval(point_values, samples):
    return dict(per_seed_pp=np.asarray(point_values).tolist(), mean_pp=float(np.mean(point_values)),
                paired_scene_ci95_pp=np.percentile(samples.mean(axis=0), [2.5,97.5]).tolist())


def main():
    w = np.random.default_rng(1701).multinomial(64, [1/64]*64, 10000)
    prior = read(RUN/"val_summary_20261125_20261126_with_clean.json")
    output = dict(seeds=list(SEEDS), split="val", scenes=64, tiles=1024,
                  units="percent for scores; percentage points for differences",
                  uncertainty="10000 paired scene bootstrap draws; averages across two fixed training seeds",
                  arms={}, comparisons_between_training={})
    metric_names = ("F1","Recall","Precision","IoU")
    all_point, all_boot = {}, {}
    for arm in ARMS:
        per_seed = {}
        points, samples = {}, {}
        for seed in SEEDS:
            counts=load_scenes(RUN/str(seed)/arm, DEST/str(seed)/arm)
            point=metrics(counts.sum(axis=0))
            boot=metrics((w@counts.reshape(64,-1)).reshape(-1,len(CELLS),4))
            per_seed[str(seed)] = {cell:{m:float(point[m][i]) for m in metric_names} for i,cell in enumerate(CELLS)}
            for i,previous in enumerate(FORWARD.values()):
                for m in metric_names:
                    assert abs(point[m][i]-prior["scores"][f"{seed}/{arm}"][previous][m])<1e-9
            for metric in metric_names:
                points.setdefault(metric,[]).append(point[metric])
                samples.setdefault(metric,[]).append(boot[metric])
        points={m:np.stack(v) for m,v in points.items()}
        samples={m:np.stack(v) for m,v in samples.items()}
        all_point[arm], all_boot[arm] = points, samples
        averages={cell:{m:float(points[m][:,i].mean()) for m in metric_names} for i,cell in enumerate(CELLS)}
        contrasts={}
        for name,terms in CONTRASTS.items():
            coef=np.array([terms.get(cell,0) for cell in CELLS])
            contrasts[name]={m:interval(points[m]@coef,samples[m]@coef) for m in metric_names}
        for m in metric_names:
            assert np.allclose(np.array(contrasts["physical_date_gap"][m]["per_seed_pp"]) +
                               np.array(contrasts["input_slot_gap"][m]["per_seed_pp"]),
                               contrasts["early_minus_late_native"][m]["per_seed_pp"])
        output["arms"][arm]=dict(means=averages, per_seed=per_seed, contrasts=contrasts)
    for name in ("physical_date_gap","input_slot_gap","early_minus_late_native"):
        coef=np.array([CONTRASTS[name].get(cell,0) for cell in CELLS])
        output["comparisons_between_training"][name+"_clean_minus_aug"]={
            m:interval((all_point["clean_only"][m]-all_point["augmentation"][m])@coef,
                       (all_boot["clean_only"][m]-all_boot["augmentation"][m])@coef)
            for m in metric_names}
    reference_dir = DEST / 'initial'
    if reference_dir.is_dir():
        design = read(reference_dir / 'design.json')
        counts = load_scenes(RUN / 'initial', reference_dir)
        scores = metrics(counts.sum(axis=0))
        boot = metrics((w @ counts.reshape(64, -1)).reshape(-1, len(CELLS), 4))
        means = {cell:{m:float(scores[m][i]) for m in metric_names} for i,cell in enumerate(CELLS)}
        for cell, archived in FORWARD.items():
            for m in metric_names:
                assert abs(means[cell][m] - prior['scores']['initial'][archived][m]) < 1e-9
        contrasts = {}
        for name, terms in CONTRASTS.items():
            coef = np.array([terms.get(cell, 0) for cell in CELLS])
            contrasts[name] = {m:interval([scores[m] @ coef], (boot[m] @ coef)[None, :]) for m in metric_names}
        output['initial_reference'] = dict(seed=design['seed'], steps=1000, means=means, contrasts=contrasts)
    save(DEST/"summary.json",output)
    for arm,data in output["arms"].items():
        print(arm, {c:(round(v["F1"],2),round(v["Recall"],2)) for c,v in data["means"].items()})
        for name in ("physical_date_gap","input_slot_gap","early_minus_late_native","early_minus_late_reverse"):
            print(name, data["contrasts"][name]["F1"])


if __name__=="__main__":
    main()
