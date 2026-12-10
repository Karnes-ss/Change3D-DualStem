"""Inference-only check: does removing brightness/contrast differences between the two dates recover haze and
colour-shift F1? Validation tiles only, no training.

Variants applied to the model inputs (in [-1, 1]) after the degradation of a view:
  none    as in evaluate.py
  oracle  the degraded image's per-channel mean/std matched to the other (clean) image; needs the degraded side
  std     both images standardised per channel to the training-set average tile mean/std; no side knowledge
Extra view: new_haze_nu, haze with a smoothly varying transmission t in [0.45, 0.75] (constant t = 0.6 gives the
evaluation's haze 0.6x + 0.4).
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "scripts", ROOT / "experiments" / "long_run", ROOT / "experiments" / "official"):
    sys.path.insert(0, str(path))
import numpy as np
import torch
import torch.nn.functional as F

import evaluate as ev
import generalize as g


def haze_nu(x, ids):
    fields = []
    for i in ids:
        r = torch.Generator().manual_seed(int(i) + 7770)
        f = F.interpolate(torch.randn(1, 1, 8, 8, generator=r), size=x.shape[-2:], mode="bicubic", align_corners=False)
        f = (f - f.min()) / (f.max() - f.min() + 1e-6)
        fields.append(f)
    t = (.45 + .3 * torch.cat(fields)).to(x.device)
    return x * t + (1 - t)


def stats(x):
    return x.mean((-2, -1), keepdim=True), x.std((-2, -1), keepdim=True) + 1e-4


def match(x, ref):
    (m, s), (rm, rs) = stats(x), stats(ref)
    return ((x - m) / s * rs + rm).clamp(-1, 1)


def standardise(x, target):
    m, s = stats(x)
    return ((x - m) / s * target[1] + target[0]).clamp(-1, 1)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--select", nargs="+", required=True, help="run:step")
    p.add_argument("--file-root", default="D:/CodexData/Change3D/LEVIR-CD-256")
    p.add_argument("--pretrained", default=str(ROOT / "weights/X3D_L.pyth"))
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    views = ev.view_functions()
    views["new_haze_nu"] = ("new", haze_nu)
    degraded = ["new_area_4x", "old_area_3x", "new_noise_s20", "new_hicd_x8", "old_haze", "new_haze",
                "old_photometric", "new_photometric", "new_haze_nu"]
    plan = [("none", v) for v in ("clean", "new_haze", "new_haze_nu")] + [("oracle", v) for v in degraded] \
        + [("std", v) for v in ["clean"] + degraded]
    results = {}
    for item in args.select:
        run, step = item.split(":")
        cfg = SimpleNamespace(**json.loads((args.runs / run / "config.json").read_text(encoding="utf-8")))
        cfg.file_root, cfg.pretrained = args.file_root, args.pretrained
        _, transform = g.BCDTransforms.get_transform_pipelines(cfg)
        if "target" not in locals():  # training-set average per-channel tile mean and std (clean tiles)
            train = g.sorted_dataset(Path(args.file_root), "train", transform, 512)
            ms, ss = [], []
            for start in range(0, 512, 32):
                pre, post, _ = g.batch(train, list(range(start, start + 32)), "cuda")
                for x in (pre, post):
                    m, s = stats(x)
                    ms.append(m)
                    ss.append(s)
            target = (torch.cat(ms).mean(0, keepdim=True), torch.cat(ss).mean(0, keepdim=True))
            print("target mean", target[0].flatten().tolist(), "std", target[1].flatten().tolist(), flush=True)
        data = g.sorted_dataset(Path(args.file_root), "val", transform, 0)
        model = g.Trainer(cfg).to("cuda").float()
        model.load_state_dict(torch.load(args.runs / run / f"step_{int(step):05d}.pth", map_location="cpu"))
        model.eval()
        counts = np.zeros((len(plan), 4), dtype=np.int64)
        for start in range(0, len(data.file_list), args.batch_size):
            ids = list(range(start, min(start + args.batch_size, len(data.file_list))))
            pre, post, target_mask = g.batch(data, ids, "cuda")
            truth = target_mask.long().flatten() * 2
            for k, (variant, view) in enumerate(plan):
                a, b, side = pre, post, None
                if views[view] is not None:
                    side, fn = views[view]
                    a, b = (fn(pre, ids), post) if side == "old" else (pre, fn(post, ids))
                if variant == "oracle":
                    a, b = (match(a, b), b) if side == "old" else (a, match(b, a))
                elif variant == "std":
                    a, b = standardise(a, target), standardise(b, target)
                predicted = (model.update_bcd(a, b) > .5).long().flatten()
                counts[k] += torch.bincount(truth + predicted, minlength=4).cpu().numpy()
            if start % 256 == 0:
                print(f"{run}: {start}/{len(data.file_list)}", flush=True)
        rows = {}
        for (variant, view), (tn, fp, fn_, tp) in zip(plan, counts):
            prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn_, 1)
            rows[f"{variant}/{view}"] = dict(F1=round(200 * prec * rec / max(prec + rec, 1e-9), 2),
                                             P=round(100 * prec, 1), R=round(100 * rec, 1))
            print(run, variant.ljust(6), view.ljust(16), rows[f"{variant}/{view}"], flush=True)
        results[run] = rows
        args.out.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
