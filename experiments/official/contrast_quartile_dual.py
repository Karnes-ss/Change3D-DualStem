"""F1 by quartile of patch contrast for diverse, diverse with test-time standardisation, and DualStem (validation set).

Reads the counts that evaluate.py cached (step 80,000, three seeds; run it with and without --test-time-std first).
Contrast is the luminance standard deviation averaged over both images, as in brightness_cue.py.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for path in (ROOT, ROOT / "scripts", ROOT / "experiments" / "long_run", HERE):
    sys.path.insert(0, str(path))
from brightness_cue import QUARTILE_VIEWS, luminance
import generalize as g

SEEDS = ("", "_s20261127", "_s20261128")
FILES = {"diverse": ("diverse", ""), "diverse_tts": ("diverse", "_tts"), "dual": ("dual", "")}  # arm: (run, suffix)
VIEWS = QUARTILE_VIEWS + ("new_blur_s2", "new_noise_s20")


def f1(c):
    return float(100 * 2 * c[3] / max(2 * c[3] + c[1] + c[2], 1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=HERE / "runs")
    p.add_argument("--file-root", required=True)
    p.add_argument("--out", type=Path, default=HERE / "contrast_quartile_dual_val.json")
    args = p.parse_args()
    cfg = SimpleNamespace(**json.loads((args.runs / "dual" / "config.json").read_text(encoding="utf-8")))
    cfg.file_root = args.file_root
    _, transform = g.BCDTransforms.get_transform_pipelines(cfg)
    data = g.sorted_dataset(cfg.file_root, "val", transform, 0)
    contrast = []
    for start in range(0, len(data.file_list), 64):
        ids = list(range(start, min(start + 64, len(data.file_list))))
        pre, post, _ = g.batch(data, ids, "cpu")
        contrast += ((luminance(pre).std((1, 2)) + luminance(post).std((1, 2))) / 2).tolist()
    contrast = np.array(contrast)
    edges = np.quantile(contrast, [0, .25, .5, .75, 1])
    q = np.clip(np.searchsorted(edges, contrast, side="right") - 1, 0, 3)

    out = dict(quartile_edges=edges.tolist(), f1={})
    for arm, (run, suffix) in FILES.items():
        out["f1"][arm] = {}
        for seed in SEEDS:
            path = args.runs / f"{run}{seed}" / f"eval_val_step80000{suffix}.npz"
            z = np.load(path)
            assert list(z["tiles"]) == list(data.file_list), path
            views = list(z["views"])
            for v in VIEWS:
                out["f1"][arm].setdefault(v, []).append([f1(z["counts"][q == i, views.index(v)].sum(0)) for i in range(4)])
    print("edges", np.round(edges, 4).tolist())
    for v in VIEWS:
        print(v)
        for arm in FILES:
            a = np.array(out["f1"][arm][v])
            print(f"  {arm:12s}", " | ".join(f"Q{i + 1} {a[:, i].mean():5.1f}" for i in range(4)))
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
