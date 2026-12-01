"""Image-only, training-split screening of translation voting from mutual SIFT matches."""
import json
import math
import os
import random
from pathlib import Path

os.environ.update(
    OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
    OPENCV_OPENCL_RUNTIME="disabled", CUDA_VISIBLE_DEVICES="-1",
)
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = Path("D:/CodexData/Change3D/LEVIR-CD-256/train")
SEED = 37
N = 128
DIRECTIONS = [(4, 0), (-4, 0), (0, 4), (0, -4)]


def features(detector, image):
    points, descriptors = detector.detectAndCompute(image, None)
    return np.float32([k.pt for k in points]).reshape(-1, 2), descriptors


def ratio_matches(matcher, source, destination):
    if source is None or destination is None or len(destination) < 2:
        return {}
    return {a.queryIdx: a.trainIdx for pair in matcher.knnMatch(source, destination, k=2)
            if len(pair) == 2 for a, b in [pair] if a.distance < .75 * b.distance}


def fit(matcher, first, second):
    x, a = first
    y, b = second
    forward, backward = ratio_matches(matcher, a, b), ratio_matches(matcher, b, a)
    pairs = [(i, j) for i,j in forward.items() if backward.get(j) == i]
    record = dict(mutual_matches=len(pairs), candidates=0, inliers=0, quadrants=0, gate=False, estimate=[0, 0])
    if not pairs:
        return record
    i, j = np.asarray(pairs).T
    vectors = y[j] - x[i]
    plausible = np.max(np.abs(vectors), axis=1) <= 16
    vectors, origins = vectors[plausible], x[i][plausible]
    record["candidates"] = len(vectors)
    if len(vectors) < 6:
        return record
    distances = np.sum((vectors[:,None] - vectors[None,:])**2, axis=-1)
    agreement = distances <= 1.5**2
    winner = int(np.argmax(agreement.sum(axis=1)))
    inliers = agreement[winner]
    count = int(inliers.sum())
    quadrants = np.unique((origins[inliers,0] >= 128).astype(int) + 2 * (origins[inliers,1] >= 128)).size
    offset = np.rint(np.median(vectors[inliers], axis=0)).astype(int).tolist()
    record.update(inliers=count, quadrants=int(quadrants))
    if count >= 6 and 2 * count > len(vectors) and quadrants >= 2 and max(map(abs, offset)) <= 8:
        record.update(gate=True, estimate=offset)
    return record


def load(name, period):
    img = cv2.imread(str(DATA / period / name), cv2.IMREAD_GRAYSCALE)
    if img is None or img.shape != (256,256):
        raise ValueError(f"Missing or invalid training image {period}/{name}")
    return img


def summarize(rows):
    residuals = np.array([r["residual_px"] for r in rows])
    before = np.array([math.hypot(*r["injected"]) for r in rows])
    n = len(rows)
    return dict(n=n, uncorrected_mean_residual_px=float(before.mean()), mean_residual_px=float(residuals.mean()),
                median_residual_px=float(np.median(residuals)), exact=int((residuals == 0).sum()),
                baseline_exact=int((before == 0).sum()), gate_pass=sum(r["gate"] for r in rows),
                nonzero=sum(r["estimate"] != [0,0] for r in rows),
                improved=int((residuals < before).sum()), worse=int((residuals > before).sum()))


def main():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(SEED)
    pool = sorted(p.name for p in (DATA / "t1").glob("*.png"))
    chosen = random.Random(SEED).sample(pool, N)
    detector, matcher = cv2.SIFT_create(), cv2.BFMatcher(cv2.NORM_L2)
    rows = []
    for index, name in enumerate(chosen):
        first = features(detector, load(name, "t1"))
        second = load(name, "t2")
        pad = cv2.copyMakeBorder(second, 4, 4, 4, 4, cv2.BORDER_REFLECT_101)
        for dx, dy in [(0,0), DIRECTIONS[index % 4]]:
            moved = pad[4-dy:260-dy, 4-dx:260-dx]
            rec = fit(matcher, first, features(detector, moved))
            ex, ey = rec["estimate"]
            rows.append(dict(tile=name, injected=[dx,dy], residual_px=math.hypot(dx-ex,dy-ey), **rec))
    data = dict(split="train", sample_seed=SEED, pool_size=len(pool), images=N, opencv=cv2.__version__,
                design="Gray default SIFT, mutual ratio <.75 both ways, candidate |dx| and |dy| <=16, largest cluster with radius 1.5, >half candidate matches and >=6 members across >=2 T1 quadrants; rounded median limited to 8 per axis. Zero if gate fails. Corrections are negatives of stored estimates.",
                caveat="Errors are relative to injected translation. A nonzero raw-image response can reflect real residual registration errors.",
                clean=summarize(rows[::2]), shift4=summarize(rows[1::2]), rows=rows)
    target = HERE / "sift_train_screen.json"
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(target)
    print(json.dumps({k: data[k] for k in ("clean","shift4")}, indent=2))


if __name__ == "__main__":
    main()
