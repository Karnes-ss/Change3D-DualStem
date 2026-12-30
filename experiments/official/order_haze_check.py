"""Two inference-only checks on the validation split for the explanations in the report. No training; the
test split is never read. The rules below were written before the first run.

A. Input order. The old image is always fed first at test time. Each view is also fed with the two images swapped
   (the change label is symmetric). For a degradation d and an order o,
       gap(o) = F1(old image degraded) - F1(new image degraded),
       content = (gap(normal) + gap(swapped)) / 2,   position = (gap(normal) - gap(swapped)) / 2.
   content is the part of the gap that stays with the image, position the part that moves with the input slot.
   Rule, for original and each structural degradation: the gap is attributed mainly to image content if the 95%
   interval of content is above 0 and |position| <= content / 3; mainly to the slot if |position| >= 3 * |content|;
   otherwise to both.
B. Haze or colour shift on both images. The same change on both dates removes the global brightness and contrast
   difference between them but keeps each image's own statistics shifted. With clean, new-only and both-image F1,
       recovered = (F1(both) - F1(new only)) / (F1(clean) - F1(new only)).
   Rule, for the seed mean of diverse under uniform haze: >= 2/3 the difference between the images accounts for most
   of the drop; <= 1/3 it does not; in between, part of it. A low value is weaker evidence than a high one, because
   the old image is then shifted as well.

Models: step 80,000 of original (seed 20261126) and, on the brightness views, diverse (three seeds). Intervals resample
the 64 validation scenes (10,000 draws, seed 1701), as in evaluate.py. The unswapped one-sided views repeat evaluate.py
and are compared with its stored results.
"""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for path in (ROOT, ROOT / "scripts", ROOT / "experiments" / "long_run", HERE):
    sys.path.insert(0, str(path))
import numpy as np
import torch

import evaluate as ev
import generalize as g

STRUCTURAL = ("area_3x", "area_8x", "blur_s2")
KINDS = STRUCTURAL + ("haze", "photometric")
RUNS = ("original", "diverse", "diverse_s20261127", "diverse_s20261128")
BRIGHTNESS = ("haze", "photometric")


def view_names(run):
    """original is scored on every kind, diverse on the brightness kinds only (its rule uses no other)."""
    kinds = KINDS if run == "original" else BRIGHTNESS
    return ["clean", "clean|swap"] + [f"{side}_{k}{o}" for k in kinds for side in ("old", "new") for o in ("", "|swap")] \
        + [f"both_{k}" for k in BRIGHTNESS]


@torch.inference_mode()
def run_counts(run, args):
    views = view_names(run)
    folder = args.runs / run
    checkpoint = folder / "step_80000.pth"
    cache = args.cache / f"order_haze_{run}.npz"
    cfg = SimpleNamespace(**json.loads((folder / "config.json").read_text(encoding="utf-8")))
    cfg.file_root, cfg.pretrained = args.file_root, args.pretrained
    _, transform = g.BCDTransforms.get_transform_pipelines(cfg)
    data = g.sorted_dataset(Path(cfg.file_root), "val", transform, 0)
    names = np.array(data.file_list)
    if cache.exists() and not args.limit:
        with np.load(cache) as src:
            if list(src["tiles"]) == list(names) and list(src["views"]) == views:
                return src["counts"], names
        raise ValueError(f"Cache identity mismatch: {cache}")
    model = g.Trainer(cfg).to("cuda").float()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()
    functions = ev.view_functions()
    n = args.limit or len(names)
    counts = np.zeros((n, len(views), 4), dtype=np.int64)
    began = time.time()
    for start in range(0, n, args.batch_size):
        ids = list(range(start, min(start + args.batch_size, n)))
        pre, post, target = g.batch(data, ids, "cuda")
        truth = target.long().flatten(1) * 2
        kinds = KINDS if run == "original" else BRIGHTNESS
        olds = {k: functions[f"old_{k}"][1](pre, ids) for k in kinds}
        news = {k: functions[f"new_{k}"][1](post, ids) for k in kinds}
        for v, view in enumerate(views):
            name, _, swap = view.partition("|")
            side, _, kind = name.partition("_")
            a = olds[kind] if side in ("old", "both") else pre
            b = news[kind] if side in ("new", "both") else post
            if swap:
                a, b = b, a
            predicted = (model.update_bcd(a, b) > .5).long().flatten(1)
            for j, row in enumerate(truth + predicted):
                counts[start + j, v] = torch.bincount(row, minlength=4).cpu().numpy()
        if start % 256 == 0:
            print(f"{run}: {start}/{n} tiles, {time.time() - began:.0f} s", flush=True)
    if not args.limit:
        args.cache.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, counts=counts, tiles=names, views=np.array(views))
        tmp.replace(cache)
    return counts, names[:n]


def compare_with_stored(run, total):
    """Largest difference in F1 (points) from evaluate.py on the views both scripts score."""
    stored = {}
    for name in ("evaluation_val_dual_scratch.json", "evaluation_val_dual_scratch3.json"):
        stored.update(json.loads((HERE / name).read_text(encoding="utf-8"))["runs"])
    old = stored[run]["views"]
    return {v: float(ev.f1(total[i]) - ev.f1(np.array(old[v]["confusion_matrix"]).reshape(4)))
            for i, v in enumerate(view_names(run)) if v in old}


def interval(draws):
    return [float(x) for x in np.percentile(draws, [2.5, 97.5])]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=HERE / "runs")
    p.add_argument("--cache", type=Path, default=HERE / "runs", help="folder for the cached counts")
    p.add_argument("--file-root", required=True)
    p.add_argument("--pretrained", default=str(ROOT / "weights/X3D_L.pyth"))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="first N tiles of the first run only")
    p.add_argument("--out", type=Path, default=HERE / "order_haze_check_val.json")
    args = p.parse_args()
    if args.limit:
        counts, _ = run_counts(RUNS[0], args)
        total = counts.sum(0)
        at = {v: i for i, v in enumerate(view_names(RUNS[0]))}
        print({v: round(float(ev.f1(total[i])), 2) for v, i in at.items()})
        return
    result = dict(split="val", step=80000, runs={}, order={}, both={})
    point, boot = {}, {}
    for run in RUNS:
        counts, names = run_counts(run, args)
        scenes = np.array([int(n.split("_")[1]) for n in names])
        ids = np.unique(scenes)
        weights = np.random.default_rng(1701).multinomial(len(ids), [1 / len(ids)] * len(ids), 10000)
        per_scene = np.stack([counts[scenes == s].sum(0) for s in ids])
        total = counts.sum(0)
        at = {v: i for i, v in enumerate(view_names(run))}
        point[run], boot[run] = ev.f1(total), ev.f1(np.einsum("bs,svk->bvk", weights, per_scene))
        result["runs"][run] = dict(views={v: dict(g.metrics(total[i].reshape(2, 2))) for v, i in at.items()},
                                   f1_minus_stored=compare_with_stored(run, total))
    diverse = [r for r in RUNS if r.startswith("diverse")]
    groups = {"original": ["original"], "diverse": diverse}
    for name, runs in groups.items():
        at = {v: i for i, v in enumerate(view_names(runs[0]))}
        f = np.mean([point[r] for r in runs], 0)
        b = np.mean([boot[r] for r in runs], 0)
        rows = {}
        for k in (KINDS + ("structural",) if name == "original" else BRIGHTNESS):
            kinds = STRUCTURAL if k == "structural" else (k,)
            gap = lambda s, o: np.mean([s[..., at[f"old_{x}{o}"]] - s[..., at[f"new_{x}{o}"]] for x in kinds], 0)
            parts = lambda s: ((gap(s, "") + gap(s, "|swap")) / 2, (gap(s, "") - gap(s, "|swap")) / 2)
            (content, position), (bc, bp) = parts(f), parts(b)
            ci = interval(bc)
            verdict = "content" if ci[0] > 0 and abs(position) <= content / 3 else \
                "slot" if abs(position) >= 3 * abs(content) else "both"
            rows[k] = dict(gap_normal=float(gap(f, "")), gap_swapped=float(gap(f, "|swap")), content=float(content),
                           content_ci95=ci, position=float(position), position_ci95=interval(bp), verdict=verdict)
            if k != "structural":
                rows[k]["f1"] = {f"{s}{o}": float(f[at[f"{s}_{k}{o}"]]) for s in ("old", "new") for o in ("", "|swap")}
        result["order"][name] = rows
        result["both"][name] = {}
        for k in BRIGHTNESS:
            rec = lambda s: (s[..., at[f"both_{k}"]] - s[..., at[f"new_{k}"]]) / (s[..., at["clean"]] - s[..., at[f"new_{k}"]])
            r = float(rec(f))
            result["both"][name][k] = dict(clean=float(f[at["clean"]]), old=float(f[at[f"old_{k}"]]),
                                           new=float(f[at[f"new_{k}"]]), both=float(f[at[f"both_{k}"]]), recovered=r,
                                           recovered_ci95=interval(rec(b)),
                                           by_seed={x: float(rec(point[x])) for x in runs},
                                           verdict="mostly the difference" if r >= 2 / 3 else
                                           "not the difference" if r <= 1 / 3 else "partly the difference")
    g.write_json(args.out, result)
    for name in groups:
        for k, row in result["order"][name].items():
            print(name, k, {x: (round(y, 2) if isinstance(y, float) else y) for x, y in row.items() if x != "f1"})
        for k, row in result["both"][name].items():
            print(name, "both", k, {x: (round(y, 2) if isinstance(y, float) else y) for x, y in row.items()})
    print("largest |F1 - stored|", {r: round(max(map(abs, x["f1_minus_stored"].values())), 3) for r, x in result["runs"].items()})


if __name__ == "__main__":
    main()
