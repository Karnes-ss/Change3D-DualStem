"""Test the final models of each arm on one-sided degradations outside their training data.

mixed only saw area-downsampled 2x/4x inputs; diverse saw a random blur/resize/noise/JPEG chain
(degradations.CHAIN: blur sigma <= 2, resize 1.5-6x, noise sigma <= 15, JPEG quality >= 30) and
never 8x, noise 20 or JPEG 20. Here one date gets a 3x/8x area downsampling, a bicubic 4x downsampling, Gaussian blur,
JPEG compression or additive noise. The clean and new_4x views repeat the training-time validation
as a check. Validation split only.
"""
import argparse
from itertools import combinations
from pathlib import Path
import sys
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--file-root", type=Path, default=Path("D:/CodexData/Change3D/LEVIR-CD-256"))
    p.add_argument("--pretrained", default=str(ROOT / "weights" / "X3D_L.pyth"))
    p.add_argument("--step", type=int, default=20000)
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="fixed random subset of validation tiles (smoke tests)")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=None,
                   help="default: every arm with a checkpoint at --step")
    p.add_argument("--out", default="generalization", help="name of the summary (.json) and counts (.npz)")
    args = p.parse_args()
    device = "cuda:0"
    cfg = SimpleNamespace(dataset="LEVIR-CD", num_perception_frame=1, num_class=1, in_height=256, in_width=256,
                          pretrained=args.pretrained)
    _, val_transform = BCDTransforms.get_transform_pipelines(cfg)
    data = sorted_dataset(args.file_root, "val", val_transform, args.limit)
    scenes = np.array([int(name.split("_")[1]) for name in data.file_list])
    runs = HERE / "runs"
    checkpoint = lambda arm: runs / arm / f"step_{args.step:05d}.pth"
    arms = args.arms or [arm for arm in ARMS if checkpoint(arm).is_file()]
    counts = {}
    for arm in arms:
        model = Trainer(cfg).to(device).float()
        model.load_state_dict(torch.load(checkpoint(arm), map_location=device))
        print(f"Evaluating {arm}", flush=True)
        counts[arm] = tile_counts(model.eval(), data, args.eval_batch_size, device)
        del model
        torch.cuda.empty_cache()
    np.savez_compressed(runs / f"{args.out}_counts.npz", scenes=scenes, views=np.array(VIEWS), **counts)

    # Paired scene bootstrap: resample the 64 validation scenes, same draw for every arm
    ids = np.unique(scenes)
    per_scene = {arm: np.stack([c[scenes == s].sum(axis=0) for s in ids]) for arm, c in counts.items()}
    weights = np.random.default_rng(1701).multinomial(len(ids), [1 / len(ids)] * len(ids), 10000)
    summary = dict(split="val", step=args.step, tiles=len(data), scenes=len(ids), views=VIEWS,
                   degradations={k: "one date only; see generalize.py" for k in DEGRADATIONS}, arms={}, contrasts={})
    for arm, c in counts.items():
        total = c.sum(axis=0)
        summary["arms"][arm] = {view: metrics(total[v].reshape(2, 2)) for v, view in enumerate(VIEWS)}
    boot = {arm: f1(np.einsum("bs,svk->bvk", weights, per_scene[arm])) for arm in arms}
    point = {arm: f1(counts[arm].sum(axis=0)) for arm in arms}
    pairs = [(b, a) for a, b in combinations(arms, 2)]  # later arm minus earlier arm, in ARMS order
    for b, a in pairs:
        summary["contrasts"][f"{b}_minus_{a}"] = {
            view: dict(F1=float(point[b][v] - point[a][v]),
                       scene_ci95=np.percentile(boot[b][:, v] - boot[a][:, v], [2.5, 97.5]).tolist())
            for v, view in enumerate(VIEWS)}
    write_json(HERE / f"{args.out}.json", summary)
    print(f"{'view':18s}" + "".join(f"{arm:>10s}" for arm in arms)
          + "".join(f"  {b}-{a} [95% CI]" for b, a in pairs))
    for v, view in enumerate(VIEWS):
        cells = []
        for b, a in pairs:
            d = summary["contrasts"][f"{b}_minus_{a}"][view]
            cells.append(f"  {d['F1']:+7.2f} [{d['scene_ci95'][0]:+.2f}, {d['scene_ci95'][1]:+.2f}]")
        print(f"{view:18s}" + "".join(f"{point[arm][v]:10.2f}" for arm in arms) + "".join(cells))


if __name__ == "__main__":
    main()
