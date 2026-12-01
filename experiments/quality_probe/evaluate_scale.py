"""Evaluate the cross-resolution continuations on the complete LEVIR-CD validation split."""
import argparse
from pathlib import Path
import random

from evaluate_resolution import BATCH, SMALL_AREA, as_scene, objects, scenes_and_examples
from score_resolution import read
from train_resolution import atomic_json, check_gpu, load_model, lower_resolution, read_label, rgb, run_lock, settings, setup, sha, verify_or_write
from train_scale import ARMS, RUN, SEEDS, STEPS, VIEWS, ScaleTrialModel
import numpy as np
from PIL import Image
import torch


EXAMPLE_VIEWS = ("new_2x", "new_4x")


def model_views(arm):
    return tuple(VIEWS) + (("both_2x", "both_4x") if arm == "mixed" else ())


def prepare_scene(data, names):
    truth = np.stack([read_label(data / "label" / name) for name in names])
    batches = []
    for start in range(0, len(names), BATCH):
        batch = names[start:start+BATCH]
        early, late = (torch.cat([rgb(data / field / name, "cuda") for name in batch])
                       for field in ("t1", "t2"))
        images = {1:(early,late)}
        for ratio in (2, 4):
            images[ratio] = lower_resolution(early,ratio), lower_resolution(late,ratio)
        batches.append((start, len(batch), images))
    return truth, batches


def measure_scene(model, names, views, examples, example_dir, truth, batches):
    masks = np.empty((len(views), *truth.shape), dtype=bool)
    for start, size, images in batches:
        early, late = images[1]
        for v, view in enumerate(views):
            if view == "both_2x" or view == "both_4x":
                a, b = images[int(view[5])]
                prediction = model(a, b)
            else:
                slot, ratio = VIEWS[view]
                a = images[ratio][0] if slot == 1 else early
                b = images[ratio][1] if slot == 2 else late
                prediction = model(a, b, slot, ratio)
            masks[v, start:start+size] = (prediction[:, 0] > .5).cpu().numpy()
    for i, name in enumerate(names):
        if name in examples:
            for view in EXAMPLE_VIEWS:
                Image.fromarray(masks[views.index(view),i].astype(np.uint8)*255).save(example_dir / f"{view}_{name}")
    scene_truth = as_scene(truth)
    counts, components = {}, {}
    labels = truth.astype(np.uint8)*2
    for view, predicted in zip(views,masks):
        counts[view] = [np.bincount(tile.ravel(), minlength=4).tolist() for tile in labels + predicted]
        components[view] = objects(scene_truth, as_scene(predicted))
    return dict(tiles=names, counts=counts, components=components)


def target(layout, examples, seed, arm):
    trained = RUN / str(seed) / arm
    directory = trained / "val"
    example_dir = directory / "examples"
    example_dir.mkdir(parents=True, exist_ok=True)
    finished = read(trained / "complete.json")
    checkpoint = trained / "final.pth"
    assert finished["steps"] == STEPS and sha(checkpoint) == finished["sha256"]
    views = model_views(arm)
    verify_or_write(directory / "protocol.json", dict(
        split="val", seed=seed, arm=arm, checkpoint_sha256=finished["sha256"], views=list(views),
        batch=BATCH, threshold=.5, scenes=len(layout), input_order="chronological",
        counts_order=["tn","fp","fn","tp"], positive_pixel="building change",
        small_max_pixels=SMALL_AREA, objects="8-neighbor components, full scene, one-to-one IoU >= 0.5",
        scene_ids=list(layout), examples=examples))
    return checkpoint, directory, example_dir, views


def evaluate(cfg, data, layout, examples, seed, arms):
    jobs = {arm:target(layout, examples, seed, arm) for arm in arms}
    wanted = set(examples.values())
    models = {}
    scene_ids = list(layout)
    random.Random(1701).shuffle(scene_ids)
    with torch.inference_mode():
        for i, sid in enumerate(scene_ids):
            names = layout[sid]
            if i % 4 == 0:
                check_gpu()
            prepared = None
            for arm,(checkpoint,directory,example_dir,views) in jobs.items():
                dest = directory / f"scene_{sid:03d}.json"
                if dest.is_file() and all((example_dir / f"{v}_{n}").is_file()
                                          for n in wanted.intersection(names) for v in EXAMPLE_VIEWS):
                    continue
                if arm not in models:
                    model = ScaleTrialModel(load_model(cfg,cfg["checkpoint"]), arm=="detail")
                    model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
                    models[arm] = model.cuda().eval()
                if prepared is None:
                    prepared = prepare_scene(data,names)
                atomic_json(dest, measure_scene(models[arm],names,views,wanted,example_dir,*prepared))
            if (i+1) % 8 == 0:
                print(f"Paired validation {seed}: {i+1}/64 scenes",flush=True)
    for _, directory, _, _ in jobs.values():
        assert len(list(directory.glob("scene_*.json"))) == 64


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,choices=SEEDS,nargs="+",default=SEEDS)
    parser.add_argument("--arms",choices=ARMS,nargs="+",default=ARMS)
    args=parser.parse_args()
    check_gpu(before=True)
    setup()
    cfg=settings()
    data=Path(cfg["dataset"]) / "val"
    layout,examples=scenes_and_examples(data,"val")
    with run_lock(RUN):
        for seed in args.seeds:
            evaluate(cfg,data,layout,examples,seed,args.arms)
            torch.cuda.empty_cache()
    print("Validation complete.",flush=True)


if __name__=="__main__":
    main()
