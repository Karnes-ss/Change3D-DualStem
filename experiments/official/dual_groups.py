"""Group means of F1 for the dual-path study (PLAN.md 3.5) from the per-tile counts that evaluate.py cached.

ImageNet-C views: clean, the 30-view mean, and means by kind, by date, by kind and date, and by severity. Main views:
clean, the 24 degraded views, the 16 chain views, the views without a brightness change, and haze plus photometric.
Rows: original and diverse (step 80,000, seed 20261126), dual trained from the start when present (step 80,000, seed
20261126, plus seeds 20261127 and 20261128 with the same seeds of diverse when present), diverse_ft and dual_ft
(step 10,000, three seeds) when present. Contrasts dual_ft - diverse_ft and dual - diverse pair by seed; the seed-1
references compare with original, and dual with diverse. Same scene bootstrap as evaluate.py. --split test reads the
caches of the one-time test evaluation.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import evaluate as ev

SEEDS = ("", "_s20261127", "_s20261128")


def load(runs, run, step, suffix, split):
    with np.load(runs / run / f"eval_{split}_step{step:05d}{suffix}.npz") as src:
        return src["counts"], [str(v) for v in src["views"]], [str(t) for t in src["tiles"]]


def groups(views, kind):
    deg = [v for v in views if v != "clean"]
    if kind == "imagenetc":
        g = {"clean": ["clean"], "all30": deg}
        for k in ("brightness", "contrast", "fog"):
            g[k] = [v for v in deg if f"_{k}_" in v]
            for side in ("old", "new"):
                g[f"{side}_{k}"] = [v for v in deg if v.startswith(side) and f"_{k}_" in v]
        for side in ("old", "new"):
            g[side] = [v for v in deg if v.startswith(side)]
        for s in range(1, 6):
            g[f"sev{s}"] = [v for v in deg if v.endswith(f"_s{s}")]
    else:
        other = [v for v in deg if not any(k in v for k in ("haze", "photometric", "gamma", "shadow"))]
        chain = [v for v in other if not any(k in v for k in ("hicd", "motion_blur"))]
        g = {"clean": ["clean"], "all24": deg, "chain16": chain, "other": other,
             "haze_photo4": [v for v in deg if "haze" in v or "photometric" in v]}
    idx = {v: i for i, v in enumerate(views)}
    return {k: [idx[v] for v in vs] for k, vs in g.items()}


def scores(counts, tiles, grp):
    scenes = np.array([int(n.split("_")[1]) for n in tiles])
    ids = np.unique(scenes)
    w = np.random.default_rng(1701).multinomial(len(ids), [1 / len(ids)] * len(ids), 10000)
    per_scene = np.stack([counts[scenes == s].sum(axis=0) for s in ids])
    point, boot = ev.f1(counts.sum(axis=0)), ev.f1(np.einsum("bs,svk->bvk", w, per_scene))
    return {k: float(point[i].mean()) for k, i in grp.items()}, {k: boot[:, i].mean(-1) for k, i in grp.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", default="val", choices=("val", "test"))
    args = p.parse_args()
    result = {}
    for kind, suffix in (("imagenetc", "_imagenetc"), ("main", "")):
        runs = {}
        scratch = [("dual", 80000)] if (args.runs / "dual").is_dir() else []
        # dual seeds 2 and 3 with the same seeds of diverse, when present
        more = [(f"{a}{s}", 80000) for a in ("diverse", "dual") for s in SEEDS[1:]] \
            if all((args.runs / f"dual{s}").is_dir() for s in SEEDS[1:]) else []
        ft = [(f"{a}{s}", 10000) for a in ("diverse_ft", "dual_ft") for s in SEEDS] \
            if (args.runs / "dual_ft").is_dir() else []
        for run, step in [("original", 80000), ("diverse", 80000)] + scratch + more + ft:
            counts, views, tiles = load(args.runs, run, step, suffix, args.split)
            grp = groups(views, kind)
            runs[run] = scores(counts, tiles, grp)
        table = {run: p for run, (p, _) in runs.items()}
        three = ([("diverse_ft", "dual_ft")] if ft else []) + ([("diverse", "dual")] if more else [])
        for a in sum(three, ()):
            table[f"{a}_mean3"] = {k: float(np.mean([runs[f"{a}{s}"][0][k] for s in SEEDS])) for k in grp}
        contrasts = {}
        for a, b in three:
            contrast = {}
            for k in grp:
                d = [runs[f"{b}{s}"][0][k] - runs[f"{a}{s}"][0][k] for s in SEEDS]
                lim = np.percentile(np.mean([runs[f"{b}{s}"][1][k] - runs[f"{a}{s}"][1][k] for s in SEEDS], 0),
                                    [2.5, 97.5])
                contrast[k] = dict(by_seed=[round(x, 2) for x in d], mean=round(float(np.mean(d)), 2),
                                   ci95=[round(float(x), 2) for x in lim], all_positive=bool(all(x > 0 for x in d)))
            contrasts[f"{b}_minus_{a}"] = contrast
        pairs = [(b, "original") for b in ("diverse",) + (("diverse_ft", "dual_ft") if ft else ())]
        if scratch:
            pairs += [("dual", "original"), ("dual", "diverse")]
        ref = {f"{b}_minus_{a}": {k: dict(delta=round(runs[b][0][k] - runs[a][0][k], 2),
                                          ci95=[round(float(x), 2) for x in np.percentile(
                                              runs[b][1][k] - runs[a][1][k], [2.5, 97.5])])
                                  for k in grp}
               for b, a in pairs}
        result[kind] = dict(table={r: {k: round(v, 2) for k, v in t.items()} for r, t in table.items()},
                            **contrasts, seed1_reference=ref)
    result["notes"] = dict(units="F1 percent; contrasts in percentage points",
                           bootstrap=dict(unit="scene", draws=10000, seed=1701, pairing="by seed"))
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
