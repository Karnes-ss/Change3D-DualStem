"""Fixed CPU-only image registration baseline for 24 positive LEVIR-CD validation tiles.

Estimation uses image pairs only. Artificial offsets are used solely for constructing
inputs and scoring outputs relative to the original T1/T2 coordinate convention.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import time
from collections import defaultdict

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  NUMEXPR_NUM_THREADS="1", OPENCV_OPENCL_RUNTIME="disabled")

import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
SEED = 20261121
MIN_RESPONSE = .30
MAX_AXIS_SHIFT = 8
HIGH_PASS_SIGMA = 2.0


def original_positive_selection(data):
    """Mirror the original sampling RNG state when protocol.json is not available yet."""
    rng = random.Random(SEED)
    groups = [defaultdict(list), defaultdict(list)]
    for path in sorted((data / "label").glob("*.png")):
        with Image.open(path) as f:
            positive = int(np.asarray(f).max() > 0)
        groups[positive][path.stem.rsplit("_", 2)[0]].append(path.name)
    negative = []
    for scene, names in sorted(groups[0].items()):
        negative.extend((scene, n) for n in rng.sample(names, min(2, len(names))))
    rng.shuffle(negative)
    directions = ([(1, 0), (-1, 0), (0, 1), (0, -1)] * ((len(negative) + 3) // 4))[:len(negative)]
    rng.shuffle(directions)
    positives = sorted(groups[1])
    rng.shuffle(positives)
    return [rng.choice(groups[1][s]) for s in positives[:24]]


def read_grayscale(path):
    with Image.open(path) as f:
        return cv2.cvtColor(np.asarray(f.convert("RGB")), cv2.COLOR_RGB2GRAY).astype(np.float32)


def estimate(before, after, window):
    def highpass(arr):
        return arr - cv2.GaussianBlur(arr, (0, 0), HIGH_PASS_SIGMA)
    (x, y), confidence = cv2.phaseCorrelate(highpass(before), highpass(after), window)
    use = confidence >= MIN_RESPONSE and max(abs(x), abs(y)) <= MAX_AXIS_SHIFT
    correction = (-int(np.rint(x)), -int(np.rint(y))) if use else (0, 0)
    return x, y, confidence, use, *correction


def main():
    begin = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("D:/CodexData/Change3D/LEVIR-CD-256"))
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "run")
    args = parser.parse_args()
    data = args.dataset / "val"
    protocol = args.output / "protocol.json"
    names = json.loads(protocol.read_text(encoding="utf8"))["sanity"] if protocol.exists() else original_positive_selection(data)
    directions = ([(1, 0), (-1, 0), (0, 1), (0, -1)] * (len(names)//4+1))[:len(names)]
    random.Random(2107).shuffle(directions)
    rows = []
    for tile, (dx, dy) in zip(names, directions):
        first, second = [read_grayscale(data / folder / tile) for folder in ("t1", "t2")]
        h, w = first.shape
        window = cv2.createHanningWindow((w,h), cv2.CV_32F)
        padded = cv2.copyMakeBorder(second, 4, 4, 4, 4, cv2.BORDER_REFLECT_101)
        for shift in (0, 1, 2, 4):
            x, y = dx*shift, dy*shift
            moved = padded[4-y:4-y+h, 4-x:4-x+w]
            ex, ey, response, use, cx, cy = estimate(first, moved, window)
            rows.append(dict(scene=Path(tile).stem.rsplit("_",2)[0],tile=tile,dx_unit=dx,dy_unit=dy,shift=shift,
                             injected_x=x,injected_y=y,estimated_x=ex,estimated_y=ey,response=response,
                             gate_pass=int(use),correction_x=cx,correction_y=cy,residual_l2_px=math.hypot(cx+x,cy+y),
                             baseline_correction=int(bool(cx or cy)) if shift==0 else "",
                             compensated_exact=int(cx+x==0 and cy+y==0)))
    with (args.output / "registration.csv").open("w", encoding="utf8", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for shift in (0,1,2,4):
        group=[r for r in rows if r["shift"]==shift]
        vals=[r["residual_l2_px"] for r in group]
        print(f'{shift}px: n={len(group)}, gate={sum(r["gate_pass"] for r in group)}, '
              f'nonzero={sum(bool(r["correction_x"] or r["correction_y"]) for r in group)}, '
              f'exact={sum(r["compensated_exact"] for r in group)}, mean={np.mean(vals):.3f} median={np.median(vals):.3f}, '
              f'better/same/worse={sum(v<shift for v in vals)}/{sum(v==shift for v in vals)}/{sum(v>shift for v in vals)}')
    print(f'Runtime: {time.perf_counter()-begin:.3f}s; OpenCV {cv2.__version__}, threads={cv2.getNumThreads()}, OpenCL={cv2.ocl.useOpenCL()}')


if __name__ == "__main__":
    main()
