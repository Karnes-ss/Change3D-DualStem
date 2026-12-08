"""Gate test (PLAN.md 3.4): clean test-set F1 of the original run at step 80,000, evaluated once.

Passes when F1 >= 90.8 (the paper reports 91.82). Only the clean view is computed, and the result file
refuses to be overwritten, so the test split is not used again before the final evaluation.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import torch

from evaluate import g


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="run directory of arm=original")
    p.add_argument("--step", type=int, default=80000)
    p.add_argument("--threshold", type=float, default=90.8)
    p.add_argument("--split", choices=("test", "val"), default="test", help="val only for smoke tests")
    p.add_argument("--checkpoint", help="file name inside the run directory (default step_<step>.pth)")
    args = p.parse_args()
    out = args.run / ("gate_test.json" if args.split == "test" else "gate_smoke_val.json")
    if out.exists():
        raise SystemExit(f"{out} exists: the gate test is evaluated once")
    cfg = SimpleNamespace(**json.loads((args.run / "config.json").read_text(encoding="utf-8")))
    if cfg.arm != "original":
        raise SystemExit("the gate test is for arm=original")
    _, transform = g.BCDTransforms.get_transform_pipelines(cfg)
    data = g.sorted_dataset(Path(cfg.file_root), args.split, transform, 0)
    model = g.Trainer(cfg).to("cuda").float()
    state = torch.load(args.run / (args.checkpoint or f"step_{args.step:05d}.pth"), map_location="cpu")
    model.load_state_dict(state["model"] if "optimizer" in state else state)
    model.eval()
    counts = np.zeros(4, dtype=np.int64)  # tn, fp, fn, tp
    with torch.inference_mode():
        for start in range(0, len(data), 16):
            ids = list(range(start, min(start + 16, len(data))))
            pre, post, target = g.batch(data, ids, "cuda")
            row = target.long().flatten() * 2 + (model.update_bcd(pre, post) > .5).long().flatten()
            counts += torch.bincount(row, minlength=4).cpu().numpy()
    metrics = g.metrics(counts.reshape(2, 2))
    f1 = 100 * metrics["F1"]
    result = dict(run=args.run.name, step=args.step, split=args.split, view="clean", tiles=len(data),
                  metrics=metrics, F1_percent=f1, threshold=args.threshold, paper_F1=91.82,
                  passed=bool(f1 >= args.threshold))
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
