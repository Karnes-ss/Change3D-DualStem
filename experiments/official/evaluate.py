"""Evaluate official-schedule runs on every pre-registered condition of PLAN.md 3.5.

Views (one date degraded unless stated):
- the 14 views of experiments/long_run/generalize.py (clean, area 3x/4x/8x, bicubic 4x, blur, JPEG, noise);
- the 6 unseen views of experiments/long_run/unseen_types.py (haze, motion blur, photometric shift);
- SILI protocol: later image bicubic-downsampled 5x/6x/8x (4x is already in the list);
- HiCD protocol (its Eq. 1): later image blurred by an isotropic or anisotropic Gaussian kernel, downsampled
  4x or 8x with a random interpolation, plus white Gaussian noise, then bicubic-upsampled back. Parameter
  ranges follow HiCD Sec. IV-A. Two readings are ours: the noise level 25/255 is used as the standard
  deviation bound, and the shorter width of an anisotropic kernel is drawn from U(0.5, longer width).
Every random draw is keyed by the tile index, so all runs see identical inputs. Per-tile confusion counts
are cached per run. The summary pairs runs by seed and resamples scenes (10,000 draws, seed 1701).
--views extra evaluates, as a separate set with its own cache, clean plus three brightness changes that
per-channel standardisation cannot undo, on either date: non-uniform haze (transmission varying smoothly in
[0.45, 0.75]; a constant 0.6 is the haze view above), a gamma tone curve (0.5) and a soft-edged shadow that halves
the brightness of 35-65% of the tile. Added with the four-cell study of PLAN.md 3.5. Runs of the
radiometric-standardisation arms standardise their inputs here too.
Use --split test only once, after all runs are final.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for path in (ROOT, ROOT / "scripts", ROOT / "experiments" / "long_run"):
    sys.path.insert(0, str(path))
import numpy as np
import torch
import torch.nn.functional as F

import generalize as g
from unseen_types import transform as unseen

UNSEEN = ("haze", "motion_blur", "photometric")
PAIRS = [("diverse_new", "diverse"), ("distill", "diverse"), ("new_distill", "diverse"),
         ("new_distill", "diverse_new"), ("new_distill", "distill"), ("diverse", "mixed"), ("wide", "mixed"),
         ("diverse", "wide"), ("mixed", "original"), ("diverse", "original"),
         ("hicd_ft_distill", "hicd_ft"), ("hicd_ft", "diverse")]  # supplementary fine-tuning pair (PLAN.md 3.5)
PAIRS += [(f"merge_{expert}_a{alpha}", "diverse")  # weight interpolation of diverse with each expert (PLAN.md 3.5)
          for expert in ("hicd_ft", "hicd_ft_distill") for alpha in ("025", "050", "075")]
PAIRS += [("dir_ft", "diverse_ft"), ("recall_ft", "diverse_ft"), ("dir_ft", "recall_ft")]  # loss study (PLAN.md 3.5)
PAIRS += [("rs_ft", "diverse_ft"), ("rs_dir_ft", "diverse_ft"), ("rs_dir_ft", "rs_ft"),  # four-cell study
          ("rs_dir_ft", "dir_ft")]
PAIRS += [("full_ft", "diverse_ft"), ("full_ft", "dir_ft")]  # full method (PLAN.md 3.5)
PAIRS += [("photo_ft", "rs_ft"), ("photo_ft", "diverse_ft"), ("full_ft", "photo_ft")]  # fair brightness check
PAIRS += [("dual_ft", "diverse_ft"), ("dual_ft", "rs_ft")]  # dual-path input stem (PLAN.md 3.5)
PAIRS += [("dual", "diverse"), ("dual", "original")]  # the same stem trained from the start


def hicd_one(x, r, scale):
    """HiCD Eq. 1 on one image (1 x 3 x H x W, in [-1, 1]) with draws from the generator r:
    blur -> downsample (random interpolation) -> noise -> bicubic up. Also used for training (hicd_ft arms)."""
    size = x.shape[-1]
    k = int(r.choice(np.arange(7, 22, 2)))
    if r.random() < .5:
        s1 = s2 = r.uniform(.1, 2.4)
        theta = 0.
    else:
        theta = r.uniform(0, np.pi)
        s1 = r.uniform(.5, 6.)
        s2 = r.uniform(.5, s1)
    grid = np.arange(k) - k // 2
    xx, yy = np.meshgrid(grid, grid)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    inv = np.linalg.inv(rot @ np.diag([s1 ** 2, s2 ** 2]) @ rot.T)
    pts = np.stack([xx, yy], -1)
    kernel = np.exp(-.5 * np.einsum("...i,ij,...j->...", pts, inv, pts))
    kernel = torch.as_tensor(kernel / kernel.sum(), dtype=x.dtype, device=x.device)
    mode = ("bilinear", "nearest", "bicubic")[int(r.integers(3))]
    sigma = r.uniform(0, 25 / 255)
    noise = torch.randn((3, size // scale, size // scale),
                        generator=torch.Generator().manual_seed(int(r.integers(2 ** 31)))).to(x.device)
    image = (x + 1) / 2
    image = F.conv2d(F.pad(image, [k // 2] * 4, mode="reflect"), kernel.expand(3, 1, k, k), groups=3)
    extra = dict(align_corners=False) if mode != "nearest" else {}
    image = F.interpolate(image, size=(size // scale, size // scale), mode=mode, **extra)
    image = image + sigma * noise
    image = F.interpolate(image, size=(size, size), mode="bicubic", align_corners=False)
    return image.clamp(0, 1) * 2 - 1


def hicd(x, ids, scale):
    """HiCD Eq. 1 on a batch in [-1, 1]; the draws for each tile are keyed by its index."""
    return torch.cat([hicd_one(x[row:row + 1], np.random.default_rng([int(tile), scale, 2401]), scale)
                      for row, tile in enumerate(ids)])


def haze_nu(x, ids):
    """Haze x * t + (1 - t) with a smooth per-tile transmission t in [0.45, 0.75] (bicubic 8 x 8 field)."""
    fields = []
    for tile in ids:
        r = torch.Generator().manual_seed(int(tile) + 7770)
        f = F.interpolate(torch.randn(1, 1, 8, 8, generator=r), size=x.shape[-2:], mode="bicubic", align_corners=False)
        fields.append((f - f.min()) / (f.max() - f.min() + 1e-6))
    t = (.45 + .3 * torch.cat(fields)).to(x.device)
    return x * t + (1 - t)


def gamma(x, ids):
    """Tone curve u ** 0.5 on [0, 1]: brighter mid-tones, a non-linear change per-channel standardisation cannot undo."""
    return ((x + 1) / 2).clamp(0, 1) ** .5 * 2 - 1


def shadow(x, ids):
    """Cloud-shadow-like darkening: one side of a random soft-edged line (35-65% of the tile) keeps half its brightness."""
    size = x.shape[-1]
    grid = torch.linspace(-1, 1, size, device=x.device)
    yy, xx = torch.meshgrid(grid, grid, indexing="ij")
    masks = []
    for tile in ids:
        r = np.random.default_rng([int(tile), 7771])
        angle, offset = r.uniform(0, 2 * np.pi), r.uniform(-.3, .3)
        distance = (xx * np.cos(angle) + yy * np.sin(angle) - offset) * size / 2  # in pixels
        masks.append(torch.sigmoid(distance / 8)[None, None])
    return ((x + 1) / 2 * (1 - .5 * torch.cat(masks))) * 2 - 1


def imagenetc_view_functions(names):
    """Clean plus ImageNet-C brightness, contrast and fog at severities 1-5 on either date (imagenetc_corruptions.py);
    fog is seeded by tile name and side."""
    import imagenetc_corruptions as ic
    stems = [Path(str(n)).stem for n in names]

    def make(kind, severity, side):
        def fn(x, ids):
            u8 = ((x.permute(0, 2, 3, 1).cpu().numpy() + 1) / 2 * 255).round().clip(0, 255).astype(np.uint8)
            out = np.stack([ic.apply(u8[j], kind, severity, stems[int(i)], side) for j, i in enumerate(ids)])
            return torch.as_tensor(out, device=x.device).permute(0, 3, 1, 2).float() / 255 * 2 - 1
        return fn

    views = {"clean": None}
    for kind in ic.KINDS:
        for severity in range(1, 6):
            for side in ("old", "new"):
                views[f"{side}_{kind}_s{severity}"] = (side, make(kind, severity, side))
    return views


def extra_view_functions():
    views = {"clean": None}
    for name, fn in (("haze_nu", haze_nu), ("gamma", gamma), ("shadow", shadow)):
        for side in ("old", "new"):
            views[f"{side}_{name}"] = (side, fn)
    return views


def view_functions():
    views = {"clean": None}
    for view in g.VIEWS[1:]:
        side, name = view.split("_", 1)
        views[view] = (side, lambda x, ids, name=name: g.DEGRADATIONS[name](x, ids))
    for name in UNSEEN:
        for side in ("old", "new"):
            views[f"{side}_{name}"] = (side, lambda x, ids, name=name: unseen(x, name, ids))
    for factor in (5, 6, 8):
        views[f"new_bicubic_{factor}x"] = ("new", lambda x, ids, f=factor: g.bicubic(x, f))
    for factor in (4, 8):
        views[f"new_hicd_x{factor}"] = ("new", lambda x, ids, f=factor: hicd(x, ids, f))
    return views


@torch.inference_mode()
def run_counts(run, args, cfg, data, names, views, arm):
    # not at the top: train_official imports this module
    from train_official import DUAL_ARMS, RS_ARMS, dual_stem, standardised_inputs
    folder = args.runs / run
    checkpoint = folder / f"step_{args.step:05d}.pth"
    cache = folder / (f"eval_{args.split}_step{args.step:05d}{'' if args.views == 'main' else '_' + args.views}"
                      f"{'_tts' if args.test_time_std else ''}.npz")
    identity = dict(tiles=names, views=np.array(list(views)), stamp=checkpoint.stat().st_mtime_ns,
                    size=checkpoint.stat().st_size, protocol=1)
    if cache.exists() and not args.limit:
        with np.load(cache) as src:
            if all(k in src and np.array_equal(src[k], v) for k, v in identity.items()):
                return src["counts"]
        raise ValueError(f"Cache identity mismatch: {cache}")
    model = g.Trainer(cfg).to("cuda").float()
    if arm in DUAL_ARMS:
        dual_stem(model)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()
    if arm in RS_ARMS or args.test_time_std:
        standardised_inputs(model)
    counts = np.zeros((len(names), len(views), 4), dtype=np.int64)
    for start in range(0, len(names), args.eval_batch_size):
        ids = list(range(start, min(start + args.eval_batch_size, len(names))))
        pre, post, target = g.batch(data, ids, "cuda")
        truth = target.long().flatten(1) * 2
        for v, (view, spec) in enumerate(views.items()):
            a, b = pre, post
            if spec is not None:
                side, fn = spec
                if side == "old":
                    a = fn(pre, ids)
                else:
                    b = fn(post, ids)
            predicted = (model.update_bcd(a, b) > .5).long().flatten(1)
            for j, row in enumerate(truth + predicted):
                counts[start + j, v] = torch.bincount(row, minlength=4).cpu().numpy()
        if start % 256 == 0:
            print(f"{run}: {start}/{len(names)} tiles", flush=True)
    if not args.limit:
        tmp = cache.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, counts=counts, **identity)
        tmp.replace(cache)
    return counts


def f1(cm):
    tn, fp, fn, tp = np.moveaxis(cm, -1, 0)
    return 100 * 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def summarize(counts, configs, scenes, views, step, split):
    names = list(views)
    degraded = [i for i, v in enumerate(names) if v != "clean"]
    # Degraded views without a brightness/contrast change (four-cell study, PLAN.md 3.5)
    other = [i for i in degraded if not any(k in names[i] for k in ("haze", "photometric", "gamma", "shadow"))] \
        if "new_area_4x" in names else []  # only for the 25 main views
    # The 16 views whose degradation type the diverse chain covers (photo_ft study, PLAN.md 3.5)
    chain = [i for i in other if not any(k in names[i] for k in ("hicd", "motion_blur"))]
    ids = np.unique(scenes)
    weights = np.random.default_rng(1701).multinomial(len(ids), [1 / len(ids)] * len(ids), 10000)

    def with_aggregates(score):  # mean and worst over degraded views, then the means over the other and chain views
        parts = [score, score[..., degraded].mean(-1, keepdims=True), score[..., degraded].min(-1, keepdims=True)]
        parts += [score[..., group].mean(-1, keepdims=True) for group in (other, chain) if group]
        return np.concatenate(parts, -1)

    columns = names + ["mean_degraded", "worst_degraded"] + (["mean_other"] if other else []) \
        + (["mean_chain"] if chain else [])
    point, boot, runs = {}, {}, {}
    for run, c in counts.items():
        total = c.sum(axis=0)
        point[run] = with_aggregates(f1(total))
        per_scene = np.stack([c[scenes == s].sum(axis=0) for s in ids])
        boot[run] = with_aggregates(f1(np.einsum("bs,svk->bvk", weights, per_scene)))
        runs[run] = dict(arm=configs[run]["arm"], seed=configs[run]["seed"],
                         views={v: g.metrics(total[i].reshape(2, 2)) for i, v in enumerate(names)},
                         f1={col: float(point[run][i]) for i, col in enumerate(columns)})
    by_arm = {}
    for run, cfg in configs.items():
        by_arm.setdefault(cfg["arm"], {})[cfg["seed"]] = run
    contrasts = {}
    for b, a in PAIRS:
        if a not in by_arm or b not in by_arm:
            continue
        seeds = sorted(set(by_arm[a]) & set(by_arm[b]))
        if not seeds:
            continue
        pairs = [(by_arm[b][s], by_arm[a][s]) for s in seeds]
        deltas = np.stack([point[x] - point[y] for x, y in pairs])
        limits = np.percentile(np.mean([boot[x] - boot[y] for x, y in pairs], axis=0), [2.5, 97.5], axis=0)
        contrasts[f"{b}_minus_{a}"] = {col: dict(by_seed=dict(zip(seeds, deltas[:, i].tolist())),
                                                 mean=float(deltas[:, i].mean()), ci95=limits[:, i].tolist(),
                                                 all_seeds_positive=bool((deltas[:, i] > 0).all()))
                                       for i, col in enumerate(columns)}
    decisions = {}
    for b in ("diverse_new", "distill", "new_distill"):
        c = contrasts.get(f"{b}_minus_diverse")
        if not c:
            continue
        stable = c["mean_degraded"]["ci95"][0] > 0 and c["mean_degraded"]["all_seeds_positive"]
        severe = all(c[v]["mean"] >= 2 and c[v]["ci95"][0] > 0 for v in ("new_area_8x", "new_hicd_x8"))
        clean_ok = c["clean"]["mean"] >= -.3
        verdict = ("clear improvement" if stable and severe else "small but stable improvement" if stable
                   else "no clear improvement")
        decisions[b] = dict(stable=stable, severe=severe, clean_ok=clean_ok,
                            verdict=verdict if clean_ok else verdict + " (clean drop above 0.3)")
    parts = [contrasts.get(f"new_distill_minus_{a}") for a in ("diverse_new", "distill")]
    if "new_distill" in decisions and all(parts):
        above = [c["mean_degraded"]["ci95"][0] > 0 for c in parts]
        decisions["new_distill"]["combination"] = (
            "complementary: above both single parts" if all(above) else
            "no gain over either single part" if not any(above) else
            "above only one single part")
    aggregates = dict(mean_degraded="mean F1 over all non-clean views", worst_degraded="lowest F1 over non-clean views")
    if other:
        aggregates["mean_other"] = "mean F1 over non-clean views without a brightness or contrast change"
    if chain:
        aggregates["mean_chain"] = "mean F1 over the views whose degradation type the diverse chain covers"
    return dict(split=split, step=step, tiles=len(scenes), scenes=len(ids), views=names, aggregates=aggregates,
                units=dict(run_metrics="fraction", f1="percent", contrasts="percentage points"),
                bootstrap=dict(unit="scene", draws=10000, seed=1701, pairing="by seed"),
                runs=runs, contrasts=contrasts, decisions=decisions)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=HERE / "runs", help="folder holding one directory per run")
    p.add_argument("--select", nargs="+", help="run directories to evaluate (default: all with the checkpoint)")
    p.add_argument("--step", type=int, default=80000)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--file-root", type=Path, help="override the dataset folder stored in config.json")
    p.add_argument("--pretrained", help="override the X3D weights path stored in config.json")
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="first N tiles only, no cache (smoke tests)")
    p.add_argument("--views", choices=("main", "extra", "imagenetc"), default="main",
                   help="main: the 25 pre-registered views; extra: clean and brightness changes that standardisation "
                        "cannot undo; imagenetc: clean and ImageNet-C brightness, contrast and fog on one date")
    p.add_argument("--test-time-std", action="store_true",
                   help="standardise both images at test time (radiometric normalisation baseline, PLAN.md 3.5); runs "
                        "are reported as <arm>_tts and cached separately")
    p.add_argument("--out", type=Path,
                   help="summary JSON (default: experiments/official/evaluation_<split>[_<views>].json)")
    args = p.parse_args()
    runs = args.select or sorted(d.name for d in args.runs.iterdir() if (d / f"step_{args.step:05d}.pth").is_file())
    if not runs:
        p.error(f"No run with step_{args.step:05d}.pth under {args.runs}")
    configs = {r: json.loads((args.runs / r / "config.json").read_text(encoding="utf-8")) for r in runs}
    if args.test_time_std:
        if any(c["arm"] in ("rs_ft", "rs_dir_ft") for c in configs.values()):
            p.error("--test-time-std is for runs trained without standardisation")
        configs = {r: dict(c, arm=c["arm"] + "_tts") for r, c in configs.items()}
    base = dict(configs[runs[0]])
    for cfg in configs.values():
        if cfg["file_root"] != base["file_root"]:
            raise ValueError("Runs were trained on different dataset folders")
    if args.file_root:
        base["file_root"] = str(args.file_root)
    if args.pretrained:
        base["pretrained"] = args.pretrained
    cfg = SimpleNamespace(**base)
    _, transform = g.BCDTransforms.get_transform_pipelines(cfg)
    data = g.sorted_dataset(Path(cfg.file_root), args.split, transform, 0)
    if args.limit:
        for key in ("file_list", "pre_images", "post_images", "label_change"):
            setattr(data, key, getattr(data, key)[:args.limit])
    names = np.array(data.file_list)
    scenes = np.array([int(n.split("_")[1]) for n in names])
    views = dict(main=view_functions, extra=extra_view_functions)[args.views]() if args.views != "imagenetc" \
        else imagenetc_view_functions(names)
    counts = {r: run_counts(r, args, cfg, data, names, views, configs[r]["arm"].removesuffix("_tts")) for r in runs}
    summary = summarize(counts, configs, scenes, views, args.step, args.split)
    extra = ("" if args.views == "main" else "_" + args.views) + ("_tts" if args.test_time_std else "")
    out = args.out or HERE / f"evaluation_{args.split}{extra}{'_smoke' if args.limit else ''}.json"
    g.write_json(out, summary)
    for b, verdict in summary["decisions"].items():
        print(f"{b} vs diverse: {verdict['verdict']}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
