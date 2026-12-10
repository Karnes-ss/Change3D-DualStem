"""Does Change3D's perception frame record which image was degraded? (analysis for the loss study, PLAN.md 3.5)

For each run, degrade either the earlier or the later image of every validation pair, take the perception-frame
features of each encoder stage (spatially averaged), and fit a linear classifier that predicts the degraded side
(earlier = 0, later = 1). Accuracy is measured by 5-fold cross-validation grouped by scene, on the degradation types
used in training. The classifier fitted on all of them is then tested on the unseen types (haze, motion blur,
photometric shift). 50% is chance. Validation tiles only; the test split is never read.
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

import evaluate as ev
import generalize as g
from train_official import frames_forward

# Degradation types of the diverse training chain that the evaluation applies to both sides (area_4x is new-only)
SEEN = ("area_3x", "bicubic_4x", "blur_s2", "noise_s20", "jpeg_q20")
UNSEEN = ("haze", "motion_blur", "photometric")


@torch.inference_mode()
def features(model, data, views, batch_size):
    """Spatially averaged perception-frame features of every stage, for each tile and view."""
    names = list(views)
    rows, labels, tiles, kinds = [], [], [], []
    for start in range(0, len(data.file_list), batch_size):
        ids = list(range(start, min(start + batch_size, len(data.file_list))))
        pre, post, _ = g.batch(data, ids, "cuda")
        for name in names:
            side, fn = views[name]
            a, b = (fn(pre, ids), post) if side == "old" else (pre, fn(post, ids))
            _, _, middle, _ = frames_forward(model, a, b)
            rows.append(torch.cat([m.float().mean((-2, -1)) for m in middle], 1).cpu())
            labels += [int(side == "new")] * len(ids)
            tiles += ids
            kinds += [name.split("_", 1)[1]] * len(ids)
    return torch.cat(rows).numpy(), np.array(labels), np.array(tiles), np.array(kinds)


def fit(x, y, steps=300, decay=1e-3):
    """L2-regularised logistic regression on standardised features (full-batch LBFGS)."""
    mean, std = x.mean(0), x.std(0) + 1e-6
    xt = torch.tensor((x - mean) / std, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    w = torch.zeros(xt.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(xt @ w + b, yt) + decay * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return lambda z: ((torch.tensor((z - mean) / std, dtype=torch.float32) @ w + b) > 0).numpy().astype(int)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--select", nargs="+", required=True)
    p.add_argument("--step", type=int, default=80000)
    p.add_argument("--file-root", type=Path, required=True)
    p.add_argument("--pretrained", required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="fixed random subset of N validation tiles (smoke tests)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    all_views = ev.view_functions()
    views = {f"{side}_{kind}": all_views[f"{side}_{kind}"] for kind in SEEN + UNSEEN for side in ("old", "new")}
    summary = dict(question="can a linear classifier read the degraded side from the perception frame?",
                   seen_types=SEEN, unseen_types=UNSEEN, chance=0.5, folds="5, grouped by scene", runs={})
    for run in args.select:
        cfg = SimpleNamespace(**json.loads((args.runs / run / "config.json").read_text(encoding="utf-8")))
        cfg.file_root, cfg.pretrained = str(args.file_root), args.pretrained
        _, transform = g.BCDTransforms.get_transform_pipelines(cfg)
        data = g.sorted_dataset(Path(cfg.file_root), "val", transform, args.limit)
        model = g.Trainer(cfg).to("cuda").float()
        model.load_state_dict(torch.load(args.runs / run / f"step_{args.step:05d}.pth", map_location="cpu"))
        model.eval()
        x, y, tiles, kinds = features(model, data, views, args.batch_size)
        scenes = np.array([int(data.file_list[t].split("_")[1]) for t in tiles])
        seen = np.isin(kinds, SEEN)
        folds = np.random.default_rng(0).permutation(np.unique(scenes)) % 5
        fold_of = dict(zip(np.unique(scenes), folds))
        fold = np.array([fold_of[s] for s in scenes])
        accs = []
        for k in range(5):
            train, test = seen & (fold != k), seen & (fold == k)
            accs.append(float((fit(x[train], y[train])(x[test]) == y[test]).mean()))
        predict = fit(x[seen], y[seen])
        unseen = {kind: float((predict(x[kinds == kind]) == y[kinds == kind]).mean()) for kind in UNSEEN}
        summary["runs"][run] = dict(arm=cfg.arm, seed=cfg.seed, feature_dim=int(x.shape[1]),
                                    seen_accuracy=float(np.mean(accs)), seen_accuracy_by_fold=accs,
                                    unseen_accuracy=unseen)
        print(run, json.dumps(summary["runs"][run]), flush=True)
    args.out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
