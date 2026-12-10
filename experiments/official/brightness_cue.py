"""How much does the brightness difference between the two dates tell about change, before and after the
radiometric standardisation of the four-cell study (PLAN.md 3.5)? No model involved; validation tiles only.

Per pixel, the luminance difference dY = Y(later) - Y(earlier) on [0, 1] is scored against the change label:
- mean |dY| in changed and unchanged pixels, and the share of changed pixels that became brighter;
- the AUC of |dY| as a change detector (0.5 = no information), from 2,000-bin histograms;
- per tile, the Spearman correlation between the changed fraction and the shift of mean luminance.
The same numbers after both images are standardised (train_official.radiometric_standardise) show how much of
this cue the standardisation removes. With --counts, the cached per-tile counts of two runs (evaluate.py) are
compared by quartile of tile contrast (luminance standard deviation, averaged over both dates), to see where the
standardised run loses. The test split is never read.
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

import generalize as g
from train_official import radiometric_standardise

BINS = 2000
QUARTILE_VIEWS = ("clean", "new_area_4x", "new_jpeg_q20", "new_hicd_x8", "new_haze")


def luminance(x):
    """x in [-1, 1], B x 3 x H x W -> B x H x W luminance on [0, 1]."""
    u = (x + 1) / 2
    return .299 * u[:, 0] + .587 * u[:, 1] + .114 * u[:, 2]


def auc(pos, neg):
    """AUC of a score from its histograms over the same ascending bins (ties count half)."""
    below = np.concatenate([[0], np.cumsum(neg)[:-1]])
    return float((pos * (below + .5 * neg)).sum() / (pos.sum() * neg.sum()))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True, help="config.json of any official run (dataset settings)")
    p.add_argument("--file-root", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--counts", type=Path, nargs=2, metavar=("CONTROL_NPZ", "OTHER_NPZ"),
                   help="eval_val_step*.npz caches of two runs to compare by tile-contrast quartile")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    cfg = SimpleNamespace(**json.loads(args.config.read_text(encoding="utf-8")))
    cfg.file_root = str(args.file_root)
    _, transform = g.BCDTransforms.get_transform_pipelines(cfg)
    data = g.sorted_dataset(args.file_root, "val", transform, 0)
    edges = np.linspace(0, 1, BINS + 1)
    result = {}
    for variant, prep in (("raw", lambda x: x), ("standardised", radiometric_standardise)):
        hist = {True: np.zeros(BINS), False: np.zeros(BINS)}
        abs_sum, count, brighter = {True: 0., False: 0.}, {True: 0, False: 0}, 0
        frac, shift, contrast = [], [], []
        for start in range(0, len(data.file_list), args.batch_size):
            ids = list(range(start, min(start + args.batch_size, len(data.file_list))))
            pre, post, label = g.batch(data, ids, "cpu")
            contrast += ((luminance(pre).std((1, 2)) + luminance(post).std((1, 2))) / 2).tolist()
            dy = luminance(prep(post)) - luminance(prep(pre))
            changed = label.reshape(dy.shape) > .5
            for flag in (True, False):
                values = dy[changed == flag].abs().numpy()
                hist[flag] += np.histogram(values, bins=edges)[0]
                abs_sum[flag] += float(values.sum())
                count[flag] += values.size
            brighter += int((dy[changed] > 0).sum())
            frac += changed.float().mean((1, 2)).tolist()
            shift += dy.mean((1, 2)).tolist()
        result[variant] = dict(
            mean_abs_dY_changed=abs_sum[True] / count[True], mean_abs_dY_unchanged=abs_sum[False] / count[False],
            changed_brighter_share=brighter / count[True], auc_abs_dY=auc(hist[True], hist[False]),
            tile_spearman_changed_fraction_vs_mean_shift=spearman(np.array(frac), np.array(shift)))
        print(variant, json.dumps({k: round(v, 4) for k, v in result[variant].items()}), flush=True)
    result.update(tiles=len(data.file_list), changed_pixels=count[True], unchanged_pixels=count[False],
                  luminance="0.299 R + 0.587 G + 0.114 B on [0, 1]", auc_bins=BINS)
    if args.counts:
        contrast = np.array(contrast)
        edges_q = np.quantile(contrast, [0, .25, .5, .75, 1])
        quartile = np.clip(np.searchsorted(edges_q, contrast, side="right") - 1, 0, 3)
        runs = [np.load(path) for path in args.counts]
        for run in runs:
            if list(run["tiles"]) != list(data.file_list):
                raise ValueError("Cached tiles differ from the validation tiles")
        f1 = lambda c: float(100 * 2 * c[3] / max(2 * c[3] + c[1] + c[2], 1))
        views = list(runs[0]["views"])
        result["by_contrast_quartile"] = dict(
            control=str(args.counts[0]), other=str(args.counts[1]), quartile_edges=edges_q.tolist(),
            f1={view: [[f1(run["counts"][quartile == i, views.index(view)].sum(0)) for run in runs] for i in range(4)]
                for view in QUARTILE_VIEWS})
        for view, rows in result["by_contrast_quartile"]["f1"].items():
            print(view.ljust(14), " | ".join(f"Q{i + 1} {a:.1f}->{b:.1f}" for i, (a, b) in enumerate(rows)), flush=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
