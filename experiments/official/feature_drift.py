"""Feature drift: how far a model's internal features move when one date is degraded (PLAN.md 3.5).

Each validation pair is fed twice to the same model, clean and with one date degraded (the views of
evaluate.py). Drift is the HiCD correlation gap used by the distill arm (train_official.correlation_gap:
pixel-pair cosine similarities, features pooled to 32x32, mean squared difference, averaged over the 4
stages), between the clean and the degraded pass:
- s1: earlier-frame self-correlation; s2: later-frame self-correlation; c: earlier x later cross-correlation;
- cfd: perception-frame self-correlation, the features the decoder reads.
It measures self-consistency, so every arm is scored the same way (distill was trained towards a clean
original teacher, not towards its own clean features). F1 of the degraded pass is kept beside it.
The summary gives, per run, the Spearman correlation between perception-frame drift and F1 over the
degraded views, and seed-paired scene-bootstrap contrasts of the mean drift. Validation split only.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import torch

from evaluate import PAIRS, f1, g, view_functions
from train_official import frames_forward, normalized

TERMS = ("s1", "s2", "c", "cfd")
SIDE = 32


def drift(clean, degraded):
    """Per-sample correlation gaps between two (old, middle, new) feature sets, averaged over stages."""
    def gap(a, b, a2=None, b2=None):
        a, b = normalized(a, SIDE), normalized(b, SIDE)
        a2 = a if a2 is None else normalized(a2, SIDE)
        b2 = b if b2 is None else normalized(b2, SIDE)
        return ((a.transpose(1, 2) @ a2 - b.transpose(1, 2) @ b2) ** 2).mean((1, 2))

    (c_old, c_mid, c_new), (d_old, d_mid, d_new) = clean, degraded
    out = []
    for i in range(4):
        out.append(torch.stack([gap(c_old[i], d_old[i]), gap(c_new[i], d_new[i]),
                                gap(c_old[i], d_old[i], c_new[i], d_new[i]), gap(c_mid[i], d_mid[i])], 1))
    return torch.stack(out).mean(0)


@torch.inference_mode()
def run_drift(run, args, cfg, data, names, views):
    folder = args.runs / run
    checkpoint = folder / f"step_{args.step:05d}.pth"
    cache = folder / f"drift_val_step{args.step:05d}.npz"
    identity = dict(tiles=names, views=np.array(list(views)), stamp=checkpoint.stat().st_mtime_ns,
                    size=checkpoint.stat().st_size, protocol=1)
    if cache.exists() and not args.limit:
        with np.load(cache) as src:
            if all(k in src and np.array_equal(src[k], v) for k, v in identity.items()):
                return src["drift"], src["counts"]
        raise ValueError(f"Cache identity mismatch: {cache}")
    model = g.Trainer(cfg).to("cuda").float()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()
    values = np.zeros((len(names), len(views), len(TERMS)), dtype=np.float32)
    counts = np.zeros((len(names), len(views), 4), dtype=np.int64)
    for start in range(0, len(names), args.eval_batch_size):
        ids = list(range(start, min(start + args.eval_batch_size, len(names))))
        pre, post, target = g.batch(data, ids, "cuda")
        truth = target.long().flatten(1) * 2
        _, *clean = frames_forward(model, pre, post)
        for v, (view, spec) in enumerate(views.items()):
            a, b = pre, post
            if spec is not None:
                side, fn = spec
                if side == "old":
                    a = fn(pre, ids)
                else:
                    b = fn(post, ids)
            prediction, *feats = frames_forward(model, a, b)
            values[start:start + len(ids), v] = drift(clean, feats).cpu().numpy()
            for j, row in enumerate(truth + (prediction > .5).long().flatten(1)):
                counts[start + j, v] = torch.bincount(row, minlength=4).cpu().numpy()
        if start % 256 == 0:
            print(f"{run}: {start}/{len(names)} tiles", flush=True)
    if not args.limit:
        tmp = cache.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, drift=values, counts=counts, **identity)
        tmp.replace(cache)
    return values, counts


def ranks(x):
    order = np.argsort(x)
    out = np.empty(len(x))
    out[order] = np.arange(len(x))
    return out


def summarize(results, configs, scenes, views):
    names = list(views)
    degraded = [i for i, v in enumerate(names) if v != "clean"]
    ids = np.unique(scenes)
    weights = np.random.default_rng(1701).multinomial(len(ids), [1 / len(ids)] * len(ids), 10000)
    runs, boot = {}, {}
    for run, (values, counts) in results.items():
        score = f1(counts.sum(axis=0))
        mean = values.mean(axis=0)
        cfd = mean[degraded, TERMS.index("cfd")]
        rho = np.corrcoef(ranks(cfd), ranks(score[degraded]))[0, 1]
        runs[run] = dict(arm=configs[run]["arm"], seed=configs[run]["seed"],
                         spearman_cfd_vs_f1=float(rho),
                         mean_degraded={t: float(mean[degraded, k].mean()) for k, t in enumerate(TERMS)},
                         views={v: dict(F1=float(score[i]), **{t: float(mean[i, k]) for k, t in enumerate(TERMS)})
                                for i, v in enumerate(names)})
        per_scene = np.stack([values[scenes == s][:, degraded].sum(axis=0) for s in ids])  # scenes x views x terms
        tiles = np.array([(scenes == s).sum() for s in ids])
        boot[run] = (weights @ per_scene.reshape(len(ids), -1)).reshape(len(weights), len(degraded), -1)
        boot[run] = boot[run].mean(axis=1) / (weights @ tiles)[:, None]  # draws x terms
    by_arm = {}
    for run, cfg in configs.items():
        by_arm.setdefault(cfg["arm"], {})[cfg["seed"]] = run
    contrasts = {}
    for b, a in PAIRS + [("diverse", "original"), ("distill", "original"), ("new_distill", "original")]:
        seeds = sorted(set(by_arm.get(a, {})) & set(by_arm.get(b, {})))
        if not seeds:
            continue
        pairs = [(by_arm[b][s], by_arm[a][s]) for s in seeds]
        deltas = np.array([[runs[x]["mean_degraded"][t] - runs[y]["mean_degraded"][t] for t in TERMS]
                           for x, y in pairs])
        limits = np.percentile(np.mean([boot[x] - boot[y] for x, y in pairs], axis=0), [2.5, 97.5], axis=0)
        contrasts[f"{b}_minus_{a}"] = {t: dict(by_seed=dict(zip(seeds, deltas[:, k].tolist())),
                                               mean=float(deltas[:, k].mean()), ci95=limits[:, k].tolist())
                                       for k, t in enumerate(TERMS)}
    return dict(views=names, terms=dict(s1="earlier frame", s2="later frame", c="earlier x later",
                                        cfd="perception frame (read by the decoder)"),
                drift="HiCD correlation gap, clean vs degraded pass of the same model, mean over tiles",
                bootstrap=dict(unit="scene", draws=10000, seed=1701, pairing="by seed"),
                runs=runs, contrasts=contrasts)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=HERE / "runs", help="folder holding one directory per run")
    p.add_argument("--select", nargs="+", help="run directories (default: all with the checkpoint)")
    p.add_argument("--step", type=int, default=80000)
    p.add_argument("--file-root", type=Path, help="override the dataset folder stored in config.json")
    p.add_argument("--pretrained", help="override the X3D weights path stored in config.json")
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="first N tiles only, no cache (smoke tests)")
    p.add_argument("--out", type=Path, help="summary JSON (default: experiments/official/feature_drift.json)")
    args = p.parse_args()
    runs = args.select or sorted(d.name for d in args.runs.iterdir() if (d / f"step_{args.step:05d}.pth").is_file())
    if not runs:
        p.error(f"No run with step_{args.step:05d}.pth under {args.runs}")
    configs = {r: json.loads((args.runs / r / "config.json").read_text(encoding="utf-8")) for r in runs}
    base = dict(configs[runs[0]])
    if args.file_root:
        base["file_root"] = str(args.file_root)
    if args.pretrained:
        base["pretrained"] = args.pretrained
    cfg = SimpleNamespace(**base)
    _, transform = g.BCDTransforms.get_transform_pipelines(cfg)
    data = g.sorted_dataset(Path(cfg.file_root), "val", transform, 0)
    if args.limit:
        for key in ("file_list", "pre_images", "post_images", "label_change"):
            setattr(data, key, getattr(data, key)[:args.limit])
    names = np.array(data.file_list)
    scenes = np.array([int(n.split("_")[1]) for n in names])
    views = view_functions()
    results = {r: run_drift(r, args, cfg, data, names, views) for r in runs}
    summary = summarize(results, configs, scenes, views)
    out = args.out or HERE / f"feature_drift{'_smoke' if args.limit else ''}.json"
    g.write_json(out, summary)
    for run, r in summary["runs"].items():
        print(f"{run}: mean drift cfd {r['mean_degraded']['cfd']:.4f}, s2 {r['mean_degraded']['s2']:.4f}, "
              f"spearman(cfd, F1) {r['spearman_cfd_vs_f1']:+.2f}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
