"""How much does DualStem use the standardised copy (validation set, clean pairs)?

For each run: the weight norms of the raw half and the copy half of the first convolution, and the root mean square of
each half's output over the old and new images of all tiles.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for path in (ROOT, ROOT / "scripts", ROOT / "experiments" / "long_run", HERE):
    sys.path.insert(0, str(path))
import generalize as g
from train_official import DUAL_FLOOR, RS_TARGET

KEY = "encoder.x3d.blocks.0.conv.conv_t.conv.weight"
RUNS = [f"{arm}{seed}:{step}" for arm, step in (("dual", 80000), ("dual_ft", 10000))
        for seed in ("", "_s20261127", "_s20261128")]


def standardised_copy(x):
    """The copy that DualPathStem builds: per-channel standardisation with a lower bound on the standard deviation."""
    mean, std, floor = (x.new_tensor(v).view(1, 3, 1, 1) for v in (*RS_TARGET, DUAL_FLOOR))
    m, s = x.mean((-2, -1), keepdim=True), x.std((-2, -1), keepdim=True)
    return ((x - m) / torch.maximum(s, floor) * std + mean).clamp(-1, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=HERE / "runs")
    p.add_argument("--select", nargs="+", default=RUNS, help="run:step")
    p.add_argument("--file-root", required=True)
    p.add_argument("--out", type=Path, default=HERE / "stem_paths_val.json")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = {}
    for item in args.select:
        run, step = item.split(":")
        w = torch.load(args.runs / run / f"step_{step}.pth", map_location=device)[KEY][:, :, 0].float()  # 24 x 6 x 3 x 3
        weights[run] = (w[:, :3], w[:, 3:])
    first = args.runs / args.select[0].split(":")[0] / "config.json"
    cfg = SimpleNamespace(**json.loads(first.read_text(encoding="utf-8")))
    cfg.file_root = args.file_root
    _, transform = g.BCDTransforms.get_transform_pipelines(cfg)
    data = g.sorted_dataset(cfg.file_root, "val", transform, 0)

    sums, count = {run: [0., 0.] for run in weights}, 0
    with torch.no_grad():
        for start in range(0, len(data.file_list), 8):
            ids = list(range(start, min(start + 8, len(data.file_list))))
            pre, post, _ = g.batch(data, ids, device)
            x = torch.cat([pre, post]).float()
            z = standardised_copy(x)
            for run, (raw, std) in weights.items():
                sums[run][0] += float((F.conv2d(x, raw, stride=1, padding=1) ** 2).sum())
                sums[run][1] += float((F.conv2d(z, std, stride=1, padding=1) ** 2).sum())
            count += x.shape[0] * 24 * 256 * 256
    out = {}
    for run, (raw, std) in weights.items():
        rms_raw, rms_std = ((s / count) ** .5 for s in sums[run])
        out[run] = dict(norm_raw=float(raw.norm()), norm_std=float(std.norm()), norm_ratio=float(std.norm() / raw.norm()),
                        rms_raw=rms_raw, rms_std=rms_std, rms_ratio=rms_std / rms_raw)
        print(f"{run:20s} norm ratio {out[run]['norm_ratio']:.2f}  output RMS ratio {out[run]['rms_ratio']:.2f}")
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
