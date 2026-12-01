"""Frozen-model validation of original and 50% overlapping Change3D image tiles."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
from PIL import Image
import torch


HERE = Path(__file__).resolve().parent
STARTS = range(0, 769, 128)
LAYOUTS = ("nonoverlap", "overlap")
ZONES = ("full", "seam", "elsewhere")


def check_gpu(before=False):
    result = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,process_name",
                                      "--format=csv,noheader"], text=True)
    for row in result.splitlines():
        pid, exe = row.split(",", 1)
        if int(pid) != os.getpid() and Path(exe.strip()).name.lower() not in {"trae.exe", "chatgpt.exe"}:
            raise RuntimeError(f"Yielding local GPU to {row}")
    if before:
        line = subprocess.check_output(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.free",
                                        "--format=csv,noheader,nounits"], text=True).strip()
        card, utilization, free = line.split(",")
        if "4050" not in card or int(utilization) > 15 or int(free) < 3800:
            raise RuntimeError(f"GPU not idle: {line}")


def load_scene(data, scene):
    layers = []
    for folder, mode in (("t1", "RGB"), ("t2", "RGB"), ("label", "L")):
        tile_rows = []
        for r in range(4):
            tiles = []
            for c in range(4):
                with Image.open(data / folder / f"val_{scene}_r{r}_c{c}.png") as im:
                    tile = np.asarray(im.convert(mode))
                assert tile.shape[:2] == (256, 256)
                tiles.append(tile)
            tile_rows.append(np.concatenate(tiles, axis=1))
        layers.append(np.concatenate(tile_rows, axis=0))
    x, y, label = layers
    def rgb(a):
        return torch.from_numpy(a).permute(2, 0, 1)[None].to("cuda", dtype=torch.float32).div_(255).sub_(.5).div_(.5)
    return rgb(x), rgb(y), label > 0


def bounds(offset):
    lo = 0 if offset == 0 else 64
    hi = 256 if offset == 768 else 192
    return slice(offset + lo, offset + hi), slice(lo, hi)


def evaluate(model, data, scene, seam):
    a, b, target = load_scene(data, scene)
    regular, overlap = (np.zeros((1024, 1024), dtype=bool) for _ in LAYOUTS)
    for y in STARTS:
        for x in STARTS:
            sy, sx = slice(y, y+256), slice(x, x+256)
            mask = (model.update_bcd(a[:, :, sy, sx].contiguous(), b[:, :, sy, sx].contiguous())[0, 0] > .5).cpu().numpy()
            if y % 256 == x % 256 == 0:
                regular[sy, sx] = mask
            dest_y, local_y = bounds(y)
            dest_x, local_x = bounds(x)
            overlap[dest_y, dest_x] = mask[local_y, local_x]
    counts = {}
    for key, mask in zip(LAYOUTS, (regular, overlap)):
        codes = 2 * target + mask
        counts[key] = {z: np.bincount(values.ravel(), minlength=4).tolist()
                       for z, values in zip(ZONES, (codes, codes[seam], codes[~seam]))}
        assert np.array_equal(np.sum([counts[key][z] for z in ZONES[1:]], axis=0), counts[key]["full"])
    cells = []
    for y in STARTS:
        for x in STARTS:
            if y % 256 == x % 256 == 0:
                continue
            region = (bounds(y)[0], bounds(x)[0])
            gt = target[region]
            original = regular[region]
            cells.append({"x": x, "y": y, "baseline_seam_positive": int((original & seam[region]).sum()),
                          "counts": {key: np.bincount((gt*2 + mask[region]).ravel(), minlength=4).tolist()
                                     for key, mask in zip(LAYOUTS, (regular, overlap))}})
    return {"scene": scene, "counts": counts, "candidate_cells": cells}


def scores(confusion):
    tn, fp, fn, tp = np.moveaxis(confusion, -1, 0)
    return {"F1": 200*tp/(2*tp+fn+fp), "IoU": 100*tp/(tp+fn+fp)}


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    temporary.replace(path)


def main():
    check_gpu(before=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    full = json.loads((HERE.parent / "full_shift/protocol.json").read_text(encoding="utf8"))
    weight = Path(full["checkpoint"])
    digest = hashlib.sha256(weight.read_bytes()).hexdigest()
    assert digest == full["checkpoint_sha256"]
    data = Path(full["dataset"]) / "val"
    scenes = sorted({int(p.name.split("_")[1]) for p in (data / "t1").glob("*.png")})
    assert len(scenes) == 64
    sys.path.insert(0, full["repo"])
    from model.trainer import Trainer
    args = SimpleNamespace(dataset="LEVIR-CD", num_perception_frame=1, num_class=1,
                           in_height=256, in_width=256, device="cuda", pretrained=full["backbone"])
    model = Trainer(args).cpu().float()
    model.load_state_dict(torch.load(weight, map_location="cpu"), strict=True)
    model = model.cuda().eval()
    seam = np.zeros((1024, 1024), dtype=bool)
    for j in (256, 512, 768):
        seam[:, j-16:j+16] = True
        seam[j-16:j+16, :] = True
    stitch = np.zeros((1024, 1024), dtype=np.uint8)
    for y in STARTS:
        for x in STARTS:
            stitch[bounds(y)[0], bounds(x)[0]] += 1
    assert np.all(stitch == 1)

    destination = HERE / "mosaic.json"
    progress = HERE / "mosaic-progress.json"
    protocol = dict(checkpoint_sha256=digest, split="val", threshold=.5, scene_count=64,
                    band_halfwidth=16, bootstrap_draws=10000, bootstrap_seed=37,
                    windows_per_scene={"nonoverlap": 16, "overlap": 49},
                    stitch="assign each pixel to nearest window center; cover entire scene, including exterior")
    rows = []
    if progress.exists():
        saved = json.loads(progress.read_text(encoding="utf8"))
        assert saved["protocol"] == protocol
        rows = saved["rows"]
        assert [r["scene"] for r in rows] == scenes[:len(rows)]
    with torch.inference_mode():
        for scene in scenes[len(rows):]:
            check_gpu()
            rows.append(evaluate(model, data, scene, seam))
            write(progress, {"protocol": protocol, "rows": rows})
            if len(rows) == 1 or len(rows) % 8 == 0:
                print(f"{len(rows)}/64 scenes", flush=True)
    del model
    torch.cuda.empty_cache()
    boot = np.random.default_rng(37).multinomial(64, [1/64]*64, size=10000)
    by_zone = {}
    for z in ZONES:
        conf = np.array([[r["counts"][layout][z] for layout in LAYOUTS] for r in rows])
        pooled = conf.sum(axis=0)
        vals = scores(pooled)
        boot_vals = scores((boot @ conf.reshape(64, -1)).reshape(-1, 2, 4))
        assert np.array_equal(pooled.sum(axis=1), np.repeat(conf[:, 0].sum(), 2))
        by_zone[z] = {"counts": dict(zip(LAYOUTS, pooled.tolist())),
                      "metrics": {k: dict(zip(LAYOUTS, m.tolist())) for k, m in vals.items()},
                      "delta_pp": {k: m[1]-m[0] for k, m in vals.items()},
                      "paired_scene_ci95_delta_pp": {k: np.percentile(m[:, 1]-m[:, 0], [2.5, 97.5]).tolist()
                                                     for k, m in boot_vals.items()}}
    candidates = [{"scene": row["scene"], "cells": row.pop("candidate_cells")} for row in rows]
    write(HERE / "candidate_cells.json", {"protocol": protocol, "rows": candidates})
    write(destination, {"protocol": protocol, "count_order": ["tn","fp","fn","tp"],
                        "per_zone": by_zone, "rows": rows})
    progress.unlink(missing_ok=True)
    print(json.dumps(by_zone), flush=True)


if __name__ == "__main__":
    main()
