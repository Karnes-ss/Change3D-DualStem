"""Compare two fixed eight-extra-window policies using disjoint cached predictions."""
import json
from pathlib import Path
import random

import numpy as np


ROOT = Path(__file__).resolve().parent
BUDGET = 8
SEED = 37


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def f1_iou(counts):
    tn, fp, fn, tp = np.moveaxis(counts.astype(float), -1, 0)
    return {"F1": 200 * tp / (2 * tp + fp + fn), "IoU": 100 * tp / (tp + fp + fn)}


def main():
    mosaic = read("mosaic.json")
    records = read("candidate_cells.json")
    assert mosaic["protocol"] == records["protocol"]
    names = ("base16", "random24", "targeted24", "all49", "spread24")
    rows = []
    details = []
    for scene, record in zip(mosaic["rows"], records["rows"]):
        assert scene["scene"] == record["scene"]
        cells = list(record["cells"])
        assert len(cells) == len({(c["x"], c["y"]) for c in cells}) == 33
        # Same deterministic draw is the random control and breaks ties for the ranked policy.
        random.Random(SEED + scene["scene"]).shuffle(cells)
        selected = sorted(cells, key=lambda c: -c["baseline_seam_positive"])[:BUDGET]
        # Fixed, label-free spatial control. Start centrally, then add the farthest candidate.
        def distance(a, b):
            return (a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2
        ordered = sorted(cells, key=lambda c: (c["y"], c["x"]))
        spread = [min(ordered, key=lambda c: distance(c, {"x": 384, "y": 384}))]
        while len(spread) < BUDGET:
            spread.append(max(ordered, key=lambda c: min(distance(c, s) for s in spread)))
        base = np.array(scene["counts"]["nonoverlap"]["full"])
        full = np.array(scene["counts"]["overlap"]["full"])
        def replace_cells(chosen):
            total = base.copy()
            for cell in chosen:
                counts = cell["counts"]
                total += np.asarray(counts["overlap"]) - np.asarray(counts["nonoverlap"])
            assert total.sum() == 1024 ** 2 and np.min(total) >= 0
            return total
        assert np.array_equal(replace_cells(cells), full)
        rows.append([base, replace_cells(cells[:BUDGET]), replace_cells(selected), full, replace_cells(spread)])
        details.append({"scene": scene["scene"], "selected_xy": [[c["x"], c["y"]] for c in selected]})
    counts = np.array(rows)
    assert counts.shape == (64, len(names), 4)
    weights = np.random.default_rng(SEED).multinomial(64, [1 / 64] * 64, size=10000)
    scores = f1_iou(counts.sum(axis=0))
    boot = f1_iou((weights @ counts.reshape(64, -1)).reshape(-1, len(names), 4))
    out = {"weight_sha256": mosaic["protocol"]["checkpoint_sha256"],
           "split": "val", "scenes": 64, "seed": SEED, "extra_window_budget": BUDGET,
           "ranking": "first-pass predicted change pixel count in 32px-wide original seam band inside each candidate assignment region; ground truth used only for scoring",
           "counts_order": ["tn", "fp", "fn", "tp"], "counts": dict(zip(names, counts.sum(axis=0).tolist())),
           "metrics": {k: dict(zip(names, v.tolist())) for k, v in scores.items()}, "comparisons": {}}
    for a, b in ((2, 0), (2, 1), (2, 4), (2, 3), (1, 0), (3, 0)):
        out["comparisons"][names[a] + "_minus_" + names[b]] = {
            k: {"delta_pp": float(values[a] - values[b]),
                "scene_ci95_pp": np.percentile(boot[k][:, a] - boot[k][:, b], [2.5, 97.5]).tolist()}
            for k, values in scores.items()}
    out["selected"] = details
    path = ROOT / "limited.json"
    path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps({k: out[k] for k in ("metrics", "comparisons")}, indent=2))


if __name__ == "__main__":
    main()
