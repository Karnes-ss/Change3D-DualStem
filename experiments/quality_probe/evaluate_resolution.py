"""Evaluate matched checkpoints on whole LEVIR scenes, with resumable per-scene counts."""
import argparse
import hashlib
import json
from pathlib import Path

from train_resolution import (ARMS, RUN, SEEDS, atomic_json, check_gpu, load_model, lower_resolution,
                              read_label, rgb, run_lock, settings, setup, sha, verify_or_write)
import numpy as np
from PIL import Image
from scipy import ndimage
import torch

VIEWS = ("clean", "low_t2", "low_t1", "both_2x", "low_t2_4x")
OBJECT_VIEWS = ("clean", "low_t2")
BATCH = 4
SMALL_AREA = 256


def scenes_and_examples(data, split):
    scene_count = {"val": 64, "test": 128}[split]
    layout = {sid: [f"{split}_{sid}_r{r}_c{c}.png" for r in range(4) for c in range(4)]
              for sid in range(1, scene_count + 1)}
    names = {name for group in layout.values() for name in group}
    for folder in ("t1", "t2", "label"):
        assert names == {p.name for p in (data / folder).glob("*.png")}
    examples = {}
    if split == "val":
        ordered = sorted(names, key=lambda n: hashlib.sha256(("quality-demo-v1-" + n).encode()).digest())
        for name in ordered:
            area = int(read_label(data / "label" / name).sum())
            if area == 0:
                examples.setdefault("empty", name)
            if 32 <= area <= 256:
                examples.setdefault("sparse", name)
            if area >= 2048:
                examples.setdefault("substantial", name)
            if len(examples) == 3:
                break
        assert len(set(examples.values())) == 3
        verify_or_write(RUN / "val_examples.json", examples)
    return layout, examples


def as_scene(tiles):
    return tiles.reshape(4, 4, 256, 256).transpose(0, 2, 1, 3).reshape(1024, 1024)


def objects(truth, prediction):
    connectivity = np.ones((3, 3), dtype=np.uint8)
    gt, ng = ndimage.label(truth, structure=connectivity)
    pred, npred = ndimage.label(prediction, structure=connectivity)
    gs = np.bincount(gt.ravel(), minlength=ng+1)
    ps = np.bincount(pred.ravel(), minlength=npred+1)
    common = truth & prediction
    codes, overlap = np.unique(gt[common].astype(np.int64)*(npred+1) + pred[common], return_counts=True)
    g_ids, p_ids = np.divmod(codes, npred+1)
    ious = overlap / (gs[g_ids] + ps[p_ids] - overlap)
    eligible = np.flatnonzero(ious >= .5)
    assigned_gt, assigned_pred = set(), set()
    for i in sorted(eligible, key=lambda k: (-ious[k], g_ids[k], p_ids[k])):
        g, p = int(g_ids[i]), int(p_ids[i])
        if g not in assigned_gt and p not in assigned_pred:
            assigned_gt.add(g)
            assigned_pred.add(p)
    return dict(gt=int(ng), hits=len(assigned_gt), predicted=int(npred),
                small_gt=int((gs[1:] <= SMALL_AREA).sum()),
                small_hits=sum(int(gs[g] <= SMALL_AREA) for g in assigned_gt))


def score_scene(model, data, names, examples, sample_dir):
    truth = np.stack([read_label(data / "label" / name) for name in names])
    masks = np.empty((len(VIEWS), *truth.shape), dtype=bool)
    for start in range(0, len(names), BATCH):
        chosen = names[start:start+BATCH]
        a, b = (torch.cat([rgb(data / folder / n, "cuda") for n in chosen]) for folder in ("t1", "t2"))
        low_a, low_b = lower_resolution(a, 2), lower_resolution(b, 2)
        versions = ((a,b), (a,low_b), (low_a,b), (low_a,low_b), (a,lower_resolution(b,4)))
        for i,(first,second) in enumerate(versions):
            masks[i, start:start+len(chosen)] = (model.update_bcd(first, second)[:,0] > .5).cpu().numpy()
    for name in examples:
        if name in names:
            mask = masks[VIEWS.index("low_t2"), names.index(name)]
            Image.fromarray(mask.astype(np.uint8)*255).save(sample_dir / name)
    counts = {}
    for i, view in enumerate(VIEWS):
        codes = 2*truth + masks[i]
        counts[view] = [np.bincount(tile.ravel(), minlength=4).tolist() for tile in codes]
    gt_scene = as_scene(truth)
    component_counts = {v: objects(gt_scene, as_scene(masks[VIEWS.index(v)])) for v in OBJECT_VIEWS}
    return dict(tiles=names, counts=counts, components=component_counts)


def evaluate(cfg, checkpoint, directory, data, split, layout, examples):
    dest = directory / split
    sample_dir = dest / "examples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    verify_or_write(dest / "protocol.json", dict(checkpoint_sha256=sha(checkpoint), split=split, views=list(VIEWS),
                    label="all pixels on original grid", threshold=.5, batch=BATCH, scenes=len(layout),
                    image_filter="non-overlapping area means, bilinear resize, align_corners=False",
                    counts_order=["tn","fp","fn","tp"], component_views=list(OBJECT_VIEWS),
                    components="8-connected per 1024x1024 original scene, one-to-one IoU >= 0.5",
                    max_small_component_area=SMALL_AREA))
    wanted = set(examples.values())
    model = None
    with torch.inference_mode():
        for sid, names in layout.items():
            outfile = dest / f"scene_{sid:03d}.json"
            images_ready = all((sample_dir / n).is_file() for n in wanted.intersection(names))
            if outfile.is_file() and images_ready:
                continue
            check_gpu()
            if model is None:
                model = load_model(cfg, checkpoint).cuda().eval()
            atomic_json(outfile, score_scene(model, data, names, wanted, sample_dir))
            if sid % 16 == 0:
                print(f"{directory.parent.name}/{directory.name} {split} {sid}/{len(layout)} scenes", flush=True)
    assert len(list(dest.glob("scene_*.json"))) == len(layout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--split", choices=("val","test"), default="val")
    parser.add_argument("--clean-control", action="store_true", help="evaluate the equal-budget clean-image control")
    args = parser.parse_args()
    check_gpu(before=True)
    setup()
    cfg = settings()
    data = Path(cfg["dataset"]) / args.split
    layout, examples = scenes_and_examples(data, args.split)
    initial = Path(cfg["checkpoint"])
    assert sha(initial) == cfg["checkpoint_sha256"]
    with run_lock(RUN):
        evaluate(cfg, initial, RUN / "initial", data, args.split, layout, examples)
        arms = ("clean_only",) if args.clean_control else ARMS
        for arm in arms:
            directory = RUN / str(args.seed) / arm
            final = directory / "final.pth"
            metadata = json.loads((directory / "complete.json").read_text(encoding="utf8"))
            assert metadata["steps"] == 1000 and metadata["sha256"] == sha(final)
            evaluate(cfg, final, directory, data, args.split, layout, examples)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
