"""Replay original augmentation draws and verify them against the completed training checkpoints."""
import json
import random

import numpy as np
import torch

from analysis_validation import RUNS
from train_long import draw_plan


def audit(run):
    folder = RUNS / run
    config = json.loads((folder/"config.json").read_text(encoding="utf8"))
    state = torch.load(folder/"latest.pth",map_location="cpu")
    spatial = random.Random(config["seed"])
    plan_rng = np.random.default_rng(config["seed"]+7)
    crop = int(7/224*config["in_width"])
    counts = {"early":0, "late":0, "clean":0}
    # These runs have an even training-set size and full batches on every step.
    assert config["train_pairs"] % config["batch_size"] == 0
    for step in range(state["step"]):
        for slot,_ in draw_plan(plan_rng,config["batch_size"]):
            if spatial.random() < .5:  # BCDTransforms.random_crop_resize
                spatial.randint(0,crop)
                spatial.randint(0,crop)
            spatial.random()  # first flip
            spatial.random()  # second flip
            swapped = spatial.random()<.5
            if slot == 0:
                counts["clean"] += 1
            else:
                late = (slot==2) != swapped
                counts["late" if late else "early"] += 1
    assert spatial.getstate() == state["python_rng"], run
    assert plan_rng.bit_generator.state == state["degradation_rng"], run
    return counts


if __name__=="__main__":
    for run in sorted(p.parent.name for p in RUNS.glob("*/latest.pth")):
        if run.split("_s")[0] in ("mixed","diverse"):
            print(run,audit(run),flush=True)
