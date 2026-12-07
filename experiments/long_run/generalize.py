"""Evaluate run directories on the same validation tiles and compare paired training seeds.

mixed only saw area-downsampled 2x/4x inputs; diverse saw a random blur/resize/noise/JPEG chain
(degradations.CHAIN: blur sigma <= 2, resize 1.5-6x, noise sigma <= 15, JPEG quality >= 30) and
never 8x, noise 20 or JPEG 20. Here one date gets a 3x/8x area downsampling, a bicubic 4x downsampling, Gaussian blur,
JPEG compression or additive noise. The clean and new_4x views repeat the training-time validation
as a check. Validation split only.
"""
import argparse
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(HERE))
import numpy as np
import torch
from data.transforms import BCDTransforms
from degradations import add_noise, bicubic, blur, jpeg, lower_resolution, resize
from model.trainer import Trainer
from reproduce_bcd import batch, metrics, sorted_dataset, write_json
from train_long import ARMS


def noise(x, sigma, ids):
    # Fixed per-tile noise so every arm sees identical inputs
    draws = torch.stack([torch.randn(x.shape[1:], generator=torch.Generator().manual_seed(int(i))) for i in ids])
    return add_noise(x, sigma, draws)


DEGRADATIONS = {
    "area_4x": lambda x, ids: lower_resolution(x, 4),  # seen in training: check against history.jsonl
    "area_3x": lambda x, ids: resize(x, 3),
    "area_8x": lambda x, ids: resize(x, 8),
    "bicubic_4x": lambda x, ids: bicubic(x, 4),
    "blur_s2": lambda x, ids: blur(x, 2.),
    "jpeg_q20": lambda x, ids: jpeg(x, 20),
    "noise_s20": lambda x, ids: noise(x, 20, ids),
}
VIEWS = ["clean", "new_area_4x"] + [f"{side}_{name}" for name in DEGRADATIONS if name != "area_4x"
                                    for side in ("old", "new")]


@torch.no_grad()
def tile_counts(model, data, eval_batch_size, device):
    """Return tiles x views x {TN, FP, FN, TP}."""
    counts = np.zeros((len(data), len(VIEWS), 4), dtype=np.int64)
    for offset in range(0, len(data), eval_batch_size):
        ids = list(range(offset, min(offset + eval_batch_size, len(data))))
        pre, post, target = batch(data, ids, device)
        truth = target.long().flatten(1) * 2
        for v, view in enumerate(VIEWS):
            if view == "clean":
                a, b = pre, post
            else:
                side, name = view.split("_", 1)
                a = DEGRADATIONS[name](pre, ids) if side == "old" else pre
                b = DEGRADATIONS[name](post, ids) if side == "new" else post
            predicted = (model.update_bcd(a, b) > .5).long().flatten(1)
            for j, row in enumerate(truth + predicted):
                counts[offset + j, v] = torch.bincount(row, minlength=4).cpu().numpy()
        if offset % 256 == 0:
            print(f"{offset}/{len(data)} tiles", flush=True)
    return counts


def f1(cm):
    tn, fp, fn, tp = np.moveaxis(cm, -1, 0)
    return 100 * 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def load_run_counts(run, config, args, cfg, data, names, scenes):
    checkpoint = run / f"step_{args.step:05d}.pth"
    cache = run / f"generalization_counts_step{args.step:05d}.npz"
    stamp = checkpoint.stat()
    identity = dict(tiles=names, scenes=scenes, views=np.array(VIEWS), arm=config["arm"], seed=config["seed"],
                    data_root=str(args.file_root.resolve()), checkpoint_bytes=stamp.st_size,
                    checkpoint_mtime_ns=stamp.st_mtime_ns)
    expected_shape = (len(data), len(VIEWS), 4)
    if not args.limit and cache.is_file():
        with np.load(cache, allow_pickle=False) as saved:
            if all(k in saved and np.array_equal(saved[k], v) for k, v in identity.items()):
                counts = saved["counts"]
                if counts.shape == expected_shape:
                    print(f"Using cached counts for {run.name}", flush=True)
                    return counts

    counts = None
    legacy = run.parent / "generalization_counts.npz"
    if (not args.limit and args.step == 20000 and legacy.is_file()
            and run.name in ("original", "mixed", "diverse") and config["arm"] == run.name
            and config["seed"] == 20261126 and Path(config["file_root"]).resolve() == args.file_root.resolve()
            and stamp.st_mtime_ns <= legacy.stat().st_mtime_ns):
        with np.load(legacy, allow_pickle=False) as saved:
            if (run.name in saved and np.array_equal(saved["views"], VIEWS)
                    and np.array_equal(saved["scenes"], scenes) and saved[run.name].shape == expected_shape):
                counts = saved[run.name]
                print(f"Importing saved validation counts for {run.name}", flush=True)
    if counts is None:
        device = "cuda:0"
        model = Trainer(cfg).to(device).float()
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        print(f"Evaluating {run.name}", flush=True)
        counts = tile_counts(model.eval(), data, args.eval_batch_size, device)
        del model
        torch.cuda.empty_cache()
    if not args.limit:
        with NamedTemporaryFile(dir=run, suffix=".npz", delete=False) as temp:
            temp_path = Path(temp.name)
        try:
            np.savez_compressed(temp_path, counts=counts, **identity)
            temp_path.replace(cache)
        finally:
            temp_path.unlink(missing_ok=True)
    return counts


def summarize(counts, configs, scenes, step, views=VIEWS):
    ids = np.unique(scenes)
    # The same draw of scenes is used for every run, every seed and every view.
    weights = np.random.default_rng(1701).multinomial(len(ids), [1 / len(ids)] * len(ids), 10000)
    summary = dict(split="val", step=step, tiles=len(scenes), scenes=len(ids), views=views,
                   units={"run_metrics": "fraction", "arm_f1": "percent", "contrasts": "percentage points"},
                   bootstrap={"unit": "scene", "draws": 10000, "seed": 1701,
                              "interval": "paired across runs; observed training seeds held fixed"},
                   runs={}, arms={}, contrasts={})
    by_arm = {}
    point, boot = {}, {}
    for name, c in counts.items():
        arm, seed = configs[name]["arm"], configs[name]["seed"]
        seed_runs = by_arm.setdefault(arm, {})
        if seed in seed_runs:
            raise ValueError(f"Duplicate run for {arm}, seed {seed}: {seed_runs[seed]} and {name}")
        seed_runs[seed] = name
        total = c.sum(axis=0)
        summary["runs"][name] = dict(arm=arm, seed=seed, views={
            view: metrics(total[v].reshape(2, 2)) for v, view in enumerate(views)})
        point[name] = f1(total)
        per_scene = np.stack([c[scenes == scene].sum(axis=0) for scene in ids])
        boot[name] = f1(np.einsum("bs,svk->bvk", weights, per_scene))

    for arm, seed_runs in by_arm.items():
        values = {}
        for v, view in enumerate(views):
            per_seed = {seed: float(point[name][v]) for seed, name in sorted(seed_runs.items())}
            scores = list(per_seed.values())
            values[view] = dict(by_seed=per_seed, mean=float(np.mean(scores)), min=min(scores), max=max(scores))
        summary["arms"][arm] = values

    for left, right in (("diverse", "mixed"), ("wide", "mixed"), ("wide", "diverse")):
        seeds = sorted(set(by_arm.get(left, {})) & set(by_arm.get(right, {})))
        if left == "wide":
            seeds = [s for s in seeds if s == 20261126]
        if not seeds:
            continue
        pairs = [(by_arm[left][s], by_arm[right][s]) for s in seeds]
        deltas = np.stack([point[a] - point[b] for a, b in pairs])
        boot_mean = np.mean([boot[a] - boot[b] for a, b in pairs], axis=0)
        limits = np.percentile(boot_mean, [2.5, 97.5], axis=0)
        values = {}
        for v, view in enumerate(views):
            diffs = deltas[:, v]
            values[view] = dict(by_seed=dict(zip(seeds, diffs.tolist())), mean=float(diffs.mean()),
                                scene_ci95=limits[:, v].tolist(),
                                same_direction=bool(np.all(diffs > 0) or np.all(diffs < 0)) if len(seeds) > 1 else None)
        summary["contrasts"][f"{left}_minus_{right}"] = values
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--file-root", type=Path, default=Path("D:/CodexData/Change3D/LEVIR-CD-256"))
    p.add_argument("--pretrained", default=str(ROOT / "weights" / "X3D_L.pyth"))
    p.add_argument("--step", type=int, default=20000)
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="fixed random subset of validation tiles (smoke tests)")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--runs", nargs="+", help="names of checkpoint directories under runs/ (default: all at --step)")
    group.add_argument("--arms", nargs="+", choices=ARMS, help="select the original unsuffixed run directories")
    p.add_argument("--out", default="generalization_seeds", help="summary file stem under experiments/long_run/")
    args = p.parse_args()
    if Path(args.out).name != args.out or args.out.lower() == "generalization" or not args.out:
        p.error("--out must be a new summary name; generalization.json is reserved")
    if args.limit < 0 or args.step <= 0 or args.eval_batch_size <= 0:
        p.error("--step and --eval-batch-size must be positive; --limit must be nonnegative")
    runs = HERE / "runs"
    checkpoint = f"step_{args.step:05d}.pth"
    requested = args.runs or args.arms or sorted(p.parent.name for p in runs.glob("*/" + checkpoint))
    if not requested or len(requested) != len(set(requested)):
        p.error("select at least one run and only select each run once")
    configs = {}
    for name in requested:
        run = runs / name
        if name != Path(name).name or run.resolve().parent != runs.resolve() or not (run / checkpoint).is_file():
            p.error(f"invalid run or missing {checkpoint}: {name}")
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        if config["arm"] not in ARMS or not isinstance(config["seed"], int):
            p.error(f"invalid arm/seed in {name}/config.json")
        configs[name] = config
    cfg = SimpleNamespace(dataset="LEVIR-CD", num_perception_frame=1, num_class=1, in_height=256, in_width=256,
                          pretrained=args.pretrained)
    _, val_transform = BCDTransforms.get_transform_pipelines(cfg)
    data = sorted_dataset(args.file_root, "val", val_transform, args.limit)
    names = np.array(data.file_list)
    scenes = np.array([int(name.split("_")[1]) for name in names])
    counts = {name: load_run_counts(runs / name, config, args, cfg, data, names, scenes)
              for name, config in configs.items()}
    summary = summarize(counts, configs, scenes, args.step)
    out = HERE / f"{args.out}.json"
    write_json(out, summary)
    print(f"Saved {len(counts)} runs, {len(data)} validation tiles to {out}", flush=True)


if __name__ == "__main__":
    main()
