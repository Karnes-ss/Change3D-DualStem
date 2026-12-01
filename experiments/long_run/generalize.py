"""Test the final original and mixed models on one-sided degradations the mixed arm never saw.

Training only showed area-downsampled 2x/4x inputs. Here one date gets a 3x/8x area downsampling,
a bicubic 4x downsampling, Gaussian blur, JPEG compression or additive noise. The clean and
new_4x views repeat the training-time validation as a check. Validation split only.
"""
import argparse
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(HERE))
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from data.transforms import BCDTransforms
from model.trainer import Trainer
from reproduce_bcd import batch, metrics, sorted_dataset, write_json
from train_long import ARMS, lower_resolution


def area(x, factor):
    # Equals lower_resolution for 2x/4x/8x; also defined for 3x (256 -> 85 pixels)
    coarse = F.interpolate(x, size=(round(x.shape[-2] / factor), round(x.shape[-1] / factor)), mode="area")
    return F.interpolate(coarse, size=x.shape[-2:], mode="bilinear", align_corners=False)


def bicubic(x, factor):
    size = (x.shape[-2] // factor, x.shape[-1] // factor)
    coarse = F.interpolate(x, size=size, mode="bicubic", align_corners=False, antialias=True)
    return F.interpolate(coarse, size=x.shape[-2:], mode="bicubic", align_corners=False).clamp(-1, 1)


def blur(x, sigma):
    radius = int(3 * sigma)
    t = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-t**2 / (2 * sigma**2))
    k = k / k.sum()
    c = x.shape[1]
    x = F.pad(x, (radius,) * 4, mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(x, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def jpeg(x, quality):
    out = []
    for image in x:
        pixels = ((image.permute(1, 2, 0).cpu().numpy() * .5 + .5) * 255).round().clip(0, 255).astype(np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="JPEG", quality=quality)
        decoded = np.asarray(Image.open(buffer).convert("RGB"), dtype=np.float32) / 255
        out.append(torch.from_numpy(decoded).permute(2, 0, 1))
    return torch.stack(out).to(x.device).sub(.5).div(.5)


def noise(x, sigma, ids):
    # Fixed per-tile noise so both arms see identical inputs; sigma on the 0-255 scale
    draws = [torch.randn(x.shape[1:], generator=torch.Generator().manual_seed(int(i))) for i in ids]
    return (x + torch.stack(draws).to(x.device) * (2 * sigma / 255)).clamp(-1, 1)


DEGRADATIONS = {
    "area_4x": lambda x, ids: lower_resolution(x, 4),  # seen in training: check against history.jsonl
    "area_3x": lambda x, ids: area(x, 3),
    "area_8x": lambda x, ids: area(x, 8),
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
    args = p.parse_args()
    device = "cuda:0"
    cfg = SimpleNamespace(dataset="LEVIR-CD", num_perception_frame=1, num_class=1, in_height=256, in_width=256,
                          pretrained=args.pretrained)
    _, val_transform = BCDTransforms.get_transform_pipelines(cfg)
    data = sorted_dataset(args.file_root, "val", val_transform, args.limit)
    scenes = np.array([int(name.split("_")[1]) for name in data.file_list])
    runs = HERE / "runs"
    counts = {}
    for arm in ARMS:
        model = Trainer(cfg).to(device).float()
        model.load_state_dict(torch.load(runs / arm / f"step_{args.step:05d}.pth", map_location=device))
        print(f"Evaluating {arm}", flush=True)
        counts[arm] = tile_counts(model.eval(), data, args.eval_batch_size, device)
        del model
        torch.cuda.empty_cache()
    np.savez_compressed(runs / "generalization_counts.npz", scenes=scenes, views=np.array(VIEWS), **counts)

    # Paired scene bootstrap: resample the 64 validation scenes, same draw for both arms
    ids = np.unique(scenes)
    per_scene = {arm: np.stack([c[scenes == s].sum(axis=0) for s in ids]) for arm, c in counts.items()}
    weights = np.random.default_rng(1701).multinomial(len(ids), [1 / len(ids)] * len(ids), 10000)
    summary = dict(split="val", step=args.step, tiles=len(data), scenes=len(ids), views=VIEWS,
                   degradations={k: "one date only; see generalize.py" for k in DEGRADATIONS}, arms={}, mixed_minus_original={})
    for arm, c in counts.items():
        total = c.sum(axis=0)
        summary["arms"][arm] = {view: metrics(total[v].reshape(2, 2)) for v, view in enumerate(VIEWS)}
    boot = {arm: f1(np.einsum("bs,svk->bvk", weights, per_scene[arm])) for arm in ARMS}
    point = {arm: f1(counts[arm].sum(axis=0)) for arm in ARMS}
    for v, view in enumerate(VIEWS):
        diff = boot["mixed"][:, v] - boot["original"][:, v]
        summary["mixed_minus_original"][view] = dict(F1=float(point["mixed"][v] - point["original"][v]),
                                                     scene_ci95=np.percentile(diff, [2.5, 97.5]).tolist())
    write_json(HERE / "generalization.json", summary)
    print(f"{'view':18s} {'original':>9s} {'mixed':>9s} {'diff':>8s}  95% CI")
    for v, view in enumerate(VIEWS):
        d = summary["mixed_minus_original"][view]
        print(f"{view:18s} {point['original'][v]:9.2f} {point['mixed'][v]:9.2f} {d['F1']:+8.2f}  "
              f"[{d['scene_ci95'][0]:+.2f}, {d['scene_ci95'][1]:+.2f}]")


if __name__ == "__main__":
    main()
