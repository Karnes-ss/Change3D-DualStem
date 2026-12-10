"""Summarise runs from per-tile counts that evaluate.py already cached, e.g. after copying the caches of runs
trained on different machines into one folder. Same statistics as evaluate.py (pairs by seed, scene bootstrap).

Each run folder needs config.json and eval_<split>_step<step>[_extra].npz; checkpoints are not needed. All caches
must cover the same tiles and views.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import evaluate as ev


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--select", nargs="+", required=True)
    p.add_argument("--step", type=int, default=10000)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--views", choices=("main", "extra", "imagenetc"), default="main")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    suffix = "" if args.views == "main" else "_" + args.views
    counts, configs, tiles, views = {}, {}, None, None
    for run in args.select:
        with np.load(args.runs / run / f"eval_{args.split}_step{args.step:05d}{suffix}.npz") as src:
            if tiles is None:
                tiles, views = src["tiles"], src["views"]
            elif not (np.array_equal(src["tiles"], tiles) and np.array_equal(src["views"], views)):
                raise ValueError(f"{run}: cached tiles or views differ from {args.select[0]}")
            counts[run] = src["counts"]
        configs[run] = json.loads((args.runs / run / "config.json").read_text(encoding="utf-8"))
    expected = list(dict(main=ev.view_functions, extra=ev.extra_view_functions)[args.views]()
                    if args.views != "imagenetc" else ev.imagenetc_view_functions(tiles))
    if list(views) != expected:
        raise ValueError("Cached views differ from the current evaluate.py view list")
    scenes = np.array([int(n.split("_")[1]) for n in tiles])
    summary = ev.summarize(counts, configs, scenes, dict.fromkeys(views), args.step, args.split)
    ev.g.write_json(args.out, summary)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
