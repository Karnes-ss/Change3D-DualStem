"""Weight interpolation between a generalist run and an expert fine-tuned from it (PLAN.md 3.5, WiSE-FT style).

theta(alpha) = (1 - alpha) * theta_base + alpha * theta_expert, parameter by parameter. Floating-point tensors
(weights and BN running statistics) are interpolated; integer buffers such as num_batches_tracked keep the base
value. The result is written as OUT/step_<STEP>.pth with a config.json, so evaluate.py treats it like a run.
No training happens here.
"""
import argparse
import json
from pathlib import Path

import torch


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", type=Path, required=True, help="run folder of the generalist (e.g. diverse)")
    p.add_argument("--base-step", type=int, default=80000)
    p.add_argument("--expert", type=Path, required=True, help="run folder of the expert fine-tuned from --base")
    p.add_argument("--expert-step", type=int, default=10000)
    p.add_argument("--alpha", type=float, required=True, help="weight of the expert, in [0, 1]")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--out-step", type=int, default=80000, help="step number used in the output file name")
    args = p.parse_args()
    if not 0 <= args.alpha <= 1:
        p.error("alpha must lie in [0, 1]")

    base = torch.load(args.base / f"step_{args.base_step:05d}.pth", map_location="cpu")
    expert = torch.load(args.expert / f"step_{args.expert_step:05d}.pth", map_location="cpu")
    if base.keys() != expert.keys():
        raise ValueError("The two checkpoints have different parameter names")
    merged = {}
    for name, a in base.items():
        b = expert[name]
        if a.shape != b.shape:
            raise ValueError(f"Shape mismatch for {name}: {tuple(a.shape)} vs {tuple(b.shape)}")
        merged[name] = (1 - args.alpha) * a + args.alpha * b if a.is_floating_point() else a.clone()

    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(merged, args.out / f"step_{args.out_step:05d}.pth")
    config = json.loads((args.base / "config.json").read_text(encoding="utf-8"))
    expert_config = json.loads((args.expert / "config.json").read_text(encoding="utf-8"))
    config.update(arm=f"merge_{expert_config['arm']}_a{round(args.alpha * 100):03d}",
                  merge=dict(base=str(args.base), base_step=args.base_step, expert=str(args.expert),
                             expert_step=args.expert_step, expert_arm=expert_config["arm"], alpha=args.alpha))
    (args.out / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    print(f"wrote {args.out} (alpha {args.alpha})")


if __name__ == "__main__":
    main()
