"""Matched CPU evaluation of the same pixels at an internal tile seam and in an interior crop."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1")

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
SEED = 37
BAND = 16


def crop(arr, axis, start, stop):
    return arr[start:stop] if axis == 0 else arr[:, start:stop]


def predict(model, a, b):
    def tensor(input_image):
        return torch.from_numpy(np.ascontiguousarray(input_image)).permute(2, 0, 1)[None].float().div_(255.).sub_(.5).div_(.5)

    prob = model.update_bcd(tensor(a), tensor(b))
    return (prob[0, 0] > .5).numpy()


def scores(counts):
    tn, fp, fn, tp = np.moveaxis(np.asarray(counts, dtype=float), -1, 0)
    return {"F1": 100 * (2 * tp) / (2 * tp + fp + fn), "IoU": 100 * tp / (tp + fp + fn)}


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    info = json.loads((HERE.parent / "full_shift/protocol.json").read_text(encoding="utf8"))
    weights = HERE.parent / "bc_trial/run/C/final.pth"
    metadata = json.loads((weights.parent / "eval_protocol.json").read_text(encoding="utf8"))
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == metadata["weight_sha256"]
    sys.path.insert(0, info["repo"])
    from model.trainer import Trainer
    args = SimpleNamespace(dataset="LEVIR-CD", num_perception_frame=1, num_class=1,
                           in_height=256, in_width=256, device="cpu", pretrained=info["backbone"])
    model = Trainer(args).cpu().float()
    model.load_state_dict(torch.load(weights, map_location="cpu"), strict=True)
    model.eval()
    data = Path(info["dataset"]) / "val"
    scenes = sorted({int(path.name.split("_")[1]) for path in (data / "t1").glob("*.png")})
    assert len(scenes) == 64
    rng = random.Random(SEED)
    axes = [0] * 32 + [1] * 32
    rng.shuffle(axes)
    plan = [(s, ax, rng.randrange(3), rng.randrange(4)) for s, ax in zip(scenes, axes)]
    rows = []
    with torch.inference_mode():
        for scene, axis, boundary, lane in plan:
            near = (boundary, lane) if axis == 0 else (lane, boundary)
            far = (near[0] + int(axis == 0), near[1] + int(axis == 1))
            tiles = []
            for r, c in (near, far):
                name = f"val_{scene}_r{r}_c{c}.png"
                values = []
                for directory, mode in (("t1", "RGB"), ("t2", "RGB"), ("label", "L")):
                    with Image.open(data / directory / name) as im:
                        values.append(np.array(im.convert(mode)))
                    assert values[-1].shape[:2] == (256, 256)
                tiles.append(values)
            glued = [np.concatenate([tiles[0][k], tiles[1][k]], axis) for k in range(3)]
            center = [crop(arr, axis, 128, 384) for arr in glued]
            stitched = np.concatenate([predict(model, t[0], t[1]) for t in tiles], axis)
            middle = predict(model, center[0], center[1])
            def band(arr, mid):
                return crop(crop(arr, axis, mid-BAND, mid+BAND), 1-axis, BAND, 256-BAND)
            target = band(glued[2], 256) > 0
            assert np.array_equal(target, band(center[2], 128) > 0)
            counts = {}
            for key, array, mid in (("separate", stitched, 256), ("centered", middle, 128)):
                prediction = band(array, mid)
                assert target.shape == prediction.shape and target.size == 32 * 224
                counts[key] = np.bincount((2 * target + prediction).ravel(), minlength=4).tolist()
            rows.append(dict(scene=scene, axis=axis, adjacent_tiles=[near, far], positive=int(target.sum()), **counts))
            if len(rows) % 16 == 0:
                print(f"{len(rows)} / {len(plan)}", flush=True)
    conf = np.asarray([[row[k] for k in ("separate", "centered")] for row in rows])
    total = conf.sum(axis=0)
    metrics = {k: x.tolist() for k, x in scores(total).items()}
    bootstrap = np.random.default_rng(SEED).multinomial(64, [1/64] * 64, size=10000)
    samples = scores((bootstrap @ conf.reshape(64, -1)).reshape(-1, 2, 4))
    ci = {k: np.nanpercentile(x[:, 1] - x[:, 0], [2.5, 97.5]).tolist() for k, x in samples.items()}
    result = dict(metric_scope="one 32x224 internal seam strip per validation scene; not whole-scene F1",
                  seed=SEED, split="val", checkpoint_sha256=metadata["weight_sha256"], device="cpu",
                  threads=1, threshold=.5, positives_scenes=sum(row["positive"]>0 for row in rows),
                  count_order=["tn", "fp", "fn", "tp"], layout_order=["separate", "centered"],
                  counts=total.tolist(), metrics=metrics, paired_scene_ci95_delta_pp=ci, rows=rows)
    output = HERE / "result.json"
    pending = output.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    pending.replace(output)
    print(json.dumps({k:v for k,v in result.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
