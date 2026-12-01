"""Screen a fixed conventional Change3D checkpoint for resolution mismatch on LEVIR-CD."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "seam_probe"))
from mosaic import check_gpu, scores

CONDITIONS = ("original", "t2_2x", "t2_4x", "both_4x")
CONTROL_CONDITIONS = ("t2_2x", "t2_2x_reverse", "t2_2x_mean_orders", "both_2x", "original_reverse")
SEED = 37


def rgb(path, device):
    with Image.open(path) as image:
        array = np.array(image.convert("RGB"))
    assert array.shape == (256, 256, 3)
    return torch.from_numpy(array).permute(2, 0, 1)[None].to(device=device, dtype=torch.float32).div_(255).sub_(.5).div_(.5)


def lower_resolution(x, factor):
    coarse = F.avg_pool2d(x, kernel_size=factor, stride=factor)
    return F.interpolate(coarse, size=x.shape[-2:], mode="bilinear", align_corners=False)


def main(controls):
    check_gpu(before=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    protocol = json.loads((HERE.parent / "full_shift" / "protocol.json").read_text(encoding="utf8"))
    weights = Path(protocol["checkpoint"])
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    assert digest == protocol["checkpoint_sha256"]
    data = Path(protocol["dataset"]) / "val"
    groups = {}
    for path in (data / "t1").glob("*.png"):
        group = int(path.name.split("_")[1])
        groups.setdefault(group, []).append(path.name)
    assert len(groups) == 64 and all(len(g) == 16 for g in groups.values())
    rng = random.Random(SEED)
    plan = {s: rng.sample(sorted(groups[s]), 2) for s in sorted(groups)}
    sys.path.insert(0, protocol["repo"])
    from model.trainer import Trainer
    cfg = SimpleNamespace(dataset="LEVIR-CD", num_perception_frame=1, num_class=1, in_height=256,
                          in_width=256, device="cuda", pretrained=protocol["backbone"])
    model = Trainer(cfg).cpu().float()
    model.load_state_dict(torch.load(weights, map_location="cpu"), strict=True)
    model = model.cuda().eval()
    conditions = CONTROL_CONDITIONS if controls else CONDITIONS
    pairs = ((1, 0), (2, 0), (3, 0)) if controls else ((1, 0), (2, 0), (3, 2))
    totals = []
    with torch.inference_mode():
        for scene, names in plan.items():
            check_gpu()
            counts = np.zeros((len(conditions), 4), dtype=np.int64)
            for name in names:
                a, b = (rgb(data / folder / name, "cuda") for folder in ("t1", "t2"))
                with Image.open(data / "label" / name) as image:
                    target = np.array(image.convert("L")) > 0
                assert target.shape == (256, 256)
                if controls:
                    low_b = lower_resolution(b, 2)
                    forward = model.update_bcd(a, low_b)
                    reverse = model.update_bcd(low_b, a)
                    predictions = (forward, reverse, (forward + reverse) / 2,
                                   model.update_bcd(lower_resolution(a, 2), low_b), model.update_bcd(b, a))
                else:
                    low_b = lower_resolution(b, 4)
                    versions = ((a, b), (a, lower_resolution(b, 2)), (a, low_b), (lower_resolution(a, 4), low_b))
                    predictions = (model.update_bcd(first, second) for first, second in versions)
                for i, prediction in enumerate(predictions):
                    mask = prediction[0, 0].cpu().numpy() > .5
                    counts[i] += np.bincount((target * 2 + mask).ravel(), minlength=4)
            totals.append(counts)
            if len(totals) % 16 == 0:
                print(f"{len(totals)}/64 scenes", flush=True)
    totals = np.stack(totals)
    summary = totals.sum(axis=0)
    assert (summary.sum(axis=1) == 128 * 256**2).all()
    assert len(set((summary[:, 2] + summary[:, 3]).tolist())) == 1
    observed = scores(summary)
    f = np.random.default_rng(SEED).multinomial(64, [1/64]*64, 10000)
    boot = scores((f @ totals.reshape(64, -1)).reshape(-1, len(conditions), 4))["F1"]
    deltas = {}
    for i, j in pairs:
        deltas[f"{conditions[i]}_minus_{conditions[j]}"] = {
            "F1_delta_pp": float(observed["F1"][i] - observed["F1"][j]),
            "paired_scene_ci95_pp": np.percentile(boot[:, i] - boot[:, j], [2.5, 97.5]).tolist()}
    result = {"split": "val", "design": "2 tiles per original scene, chosen uniformly without reading labels",
              "seed": SEED, "scene_count": 64, "tiles": 128, "plan": plan,
              "resolution": "area average followed by bilinear resizing to 256x256, no spatial shift",
              "threshold": .5, "counts_order": ["tn","fp","fn","tp"], "checkpoint_sha256": digest,
              "checkpoint_training_steps": 1000, "device": "local CUDA, FP32", "scoring_region": "entire tile",
              "counts": dict(zip(conditions, summary.tolist())),
              "scores_percent": {key: dict(zip(conditions, v.tolist())) for key, v in observed.items()},
              "comparisons": deltas}
    if controls:
        previous = json.loads((HERE / "result.json").read_text(encoding="utf8"))
        assert previous["counts"]["t2_2x"] == result["counts"]["t2_2x"]
        assert previous["checkpoint_sha256"] == digest
        assert list(previous["plan"].values()) == list(plan.values())
    dest = HERE / ("controls.json" if controls else "result.json")
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(dest)
    print(json.dumps({"scores": result["scores_percent"], "comparisons": deltas}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", action="store_true", help="check temporal order and both dates degraded at 2x")
    main(parser.parse_args().controls)
