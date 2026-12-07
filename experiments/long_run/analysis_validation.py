"""Shared validation-only setup for the error and degradation studies."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import generalize as g

RUNS = g.HERE / "runs"
# Where load_model reads checkpoints; setup() points it at --runs-root and --step.
CHECKPOINT = dict(root=RUNS, name="step_20000.pth")


def setup(stem):
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default=stem)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--runs-root", type=Path, default=RUNS, help="e.g. experiments/official/runs")
    parser.add_argument("--step", type=int, default=20000)
    args = parser.parse_args()
    CHECKPOINT.update(root=args.runs_root, name=f"step_{args.step:05d}.pth")
    if Path(args.out).name != args.out or args.out in ("generalization", "generalization_seeds"):
        parser.error("Choose a separate output stem")
    if args.limit < 0 or args.batch_size < 1:
        parser.error("Invalid batch size or limit")
    if args.limit and args.out == stem:
        args.out += "_smoke"
    root = CHECKPOINT["root"]
    runs = args.runs or sorted(p.parent.name for p in root.glob(f"*/{CHECKPOINT['name']}"))
    if not runs or len(set(runs)) != len(runs) or any(Path(r).name != r for r in runs):
        parser.error("Invalid run list")
    configs = {r: json.loads((root/r/"config.json").read_text(encoding="utf8")) for r in runs}
    base = configs[runs[0]]
    for cfg in configs.values():
        for key in ("file_root", "pretrained", "dataset", "num_perception_frame", "num_class", "in_height", "in_width"):
            if cfg[key] != base[key]:
                raise ValueError(f"Inconsistent {key}")
    cfg = SimpleNamespace(**base)
    torch.set_num_threads(4)
    _, transform = g.BCDTransforms.get_transform_pipelines(cfg)
    data = g.sorted_dataset(Path(cfg.file_root), "val", transform, 0)
    # Keep original tile indices even for a subset: they seed per-tile noise and motion angles.
    ids = np.arange(len(data))
    if args.limit and args.limit < len(data):
        ids = np.sort(np.random.default_rng(2026).choice(ids, args.limit, replace=False))
    return args, configs, cfg, data, ids


def load_model(run, cfg):
    model = g.Trainer(cfg).to("cuda").float()
    model.load_state_dict(torch.load(CHECKPOINT["root"]/run/CHECKPOINT["name"], map_location="cpu"))
    return model.eval()


def scenes_for(data, ids):
    return np.array([int(data.file_list[i].split("_")[1]) for i in ids])


def save(path, result):
    g.write_json(path, result)
