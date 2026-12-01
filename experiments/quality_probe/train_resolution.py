"""Matched LEVIR-CD training with or without resolution-matched perception supervision."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

from screen import check_gpu, lower_resolution, rgb
from profile_distillation import pooled_feature, STAGE
import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
RUN = HERE / "resolution_trial"
sys.path.insert(0, str(HERE.parent / "bc_trial"))
from train_pair import atomic_json, atomic_torch, run_lock, verify_or_write

STEPS = 1000
SEEDS = (20261125, 20261126)
ARMS = ("augmentation", "perception")


def settings():
    return json.loads((HERE.parent / "full_shift" / "protocol.json").read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def load_model(cfg, checkpoint):
    sys.path.insert(0, cfg["repo"])
    from model.trainer import Trainer
    args = SimpleNamespace(dataset="LEVIR-CD", num_perception_frame=1, num_class=1,
                           in_height=256, in_width=256, device="cuda", pretrained=cfg["backbone"])
    model = Trainer(args).cpu().float()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
    return model


def read_label(path):
    with Image.open(path) as image:
        label = np.array(image.convert("L")) > 0
    assert label.shape == (256, 256)
    return label


def make_schedule(data, seed):
    names = sorted(p.name for p in (data / "t1").glob("*.png"))
    assert len(names) == 7120
    rng = random.Random(seed)
    samples = rng.sample(names, STEPS)
    views = ["clean"] * 500 + ["low_t1"] * 250 + ["low_t2"] * 250
    rng.shuffle(views)
    return [{"tile": tile, "view": view} for tile, view in zip(samples, views)]


def train_one(cfg, data, seed, arm, plan, common, directory):
    directory.mkdir(parents=True, exist_ok=True)
    protocol = dict(common, arm=arm)
    if arm == "clean_only":
        protocol["training_views"] = {"clean": STEPS, "low_t1": 0, "low_t2": 0}
    verify_or_write(directory / "protocol.json", protocol)
    final = directory / "final.pth"
    complete = directory / "complete.json"
    if complete.is_file():
        record = json.loads(complete.read_text(encoding="utf8"))
        assert record["steps"] == STEPS and record["sha256"] == sha(final)
        return

    student = load_model(cfg, cfg["checkpoint"])
    from model.utils import BCEDiceLoss
    teacher = copy.deepcopy(student).requires_grad_(False).cuda().eval() if arm == "perception" else None
    student.cuda().train()
    optimizer = torch.optim.Adam(student.parameters(), lr=2e-4, betas=(.9, .99), weight_decay=1e-4, foreach=False)
    history = []
    resume = directory / "latest.pth"
    feature_grad = None
    if resume.is_file():
        state = torch.load(resume, map_location="cpu")
        assert state["protocol"] == protocol
        student.load_state_dict(state["student"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        history, feature_grad = state["history"], state["feature_gradient_norm"]
        del state
    start = time.perf_counter()
    for index in range(len(history), STEPS):
        if index % 20 == 0:
            check_gpu()
        torch.manual_seed(seed + index + 1)
        row = plan[index]
        view = "clean" if arm == "clean_only" else row["view"]
        a, b = (rgb(data / f / row["tile"], "cuda") for f in ("t1", "t2"))
        mask = torch.from_numpy(read_label(data / "label" / row["tile"])).to("cuda", dtype=torch.float32)[None, None]
        target = None
        if teacher is not None and view != "clean":
            with torch.no_grad():
                target = pooled_feature(teacher.encoder(a, b)[STAGE][0])
        if view == "low_t1":
            a = lower_resolution(a, 2)
        if view == "low_t2":
            b = lower_resolution(b, 2)
        optimizer.zero_grad(set_to_none=True)
        features = [level[0] for level in student.encoder(a, b)]
        prediction = student.decoder(features)
        supervised = BCEDiceLoss(prediction, mask)
        loss = supervised
        distance_value = 0.
        if target is not None:
            distance = .5 * (pooled_feature(features[STAGE]) - target).square().sum(dim=1).mean()
            if feature_grad is None:
                grad = torch.autograd.grad(.1 * distance, student.encoder.fc[STAGE][0].weight, retain_graph=True)[0]
                feature_grad = grad.norm().item()
                assert math.isfinite(feature_grad) and feature_grad > 0
            loss = supervised + .1 * distance
            distance_value = distance.item()
        loss.backward()
        optimizer.step()
        values = [supervised.item(), distance_value, loss.item()]
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"Nonfinite loss at update {index+1}")
        history.append(values)
        if len(history) % 50 == 0:
            atomic_torch(resume, dict(protocol=protocol, student=student.state_dict(), optimizer=optimizer.state_dict(),
                                      history=history, feature_gradient_norm=feature_grad))
        if len(history) % 250 == 0:
            print(f"{seed} {arm} {len(history)}/{STEPS}, {time.perf_counter()-start:.0f}s this session", flush=True)
    if teacher is not None:
        assert feature_grad is not None and all(p.grad is None for p in teacher.parameters())
    assert all(torch.isfinite(p).all().item() for p in student.parameters())
    atomic_torch(final, student.state_dict())
    atomic_json(directory / "losses.json", dict(columns=["supervised", "unweighted_feature", "total"], rows=history))
    atomic_json(complete, dict(steps=len(history), sha256=sha(final), feature_gradient_norm=feature_grad))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--clean-control", action="store_true", help="only run the equal-budget clean-image control")
    args = parser.parse_args()
    check_gpu(before=True)
    setup()
    cfg = settings()
    assert sha(Path(cfg["checkpoint"])) == cfg["checkpoint_sha256"]
    data = Path(cfg["dataset"]) / "train"
    directory = RUN / str(args.seed)
    directory.mkdir(parents=True, exist_ok=True)
    with run_lock(directory):
        plan = make_schedule(data, args.seed)
        verify_or_write(directory / "schedule.json", plan)
        common = dict(seed=args.seed, steps=STEPS, batch_size=1, split="train", precision="FP32",
                      checkpoint_sha256=cfg["checkpoint_sha256"], schedule_sha256=sha(directory/"schedule.json"),
                      training_views={"clean": 500, "low_t1": 250, "low_t2": 250},
                      resolution="2x area average then bilinear resize", evaluation_threshold=.5,
                      objective="full-tile BCE+Dice; perception arm adds 0.1 times half squared unit-feature "
                                "distance on 2x2 pooled stage 2 on the 500 degraded pairs only",
                      optimizer="fresh Adam, lr=0.0002, betas=(0.9,0.99), weight decay=0.0001",
                      teacher="frozen initial checkpoint, eval mode, same two clean frames",
                      primary="micro pixel F1 when t2 alone is downsampled 2x, on whole tiles",
                      validation_views=["clean", "low_t2", "low_t1", "both_2x", "low_t2_4x"],
                      endpoint="fixed update 1000", torch=str(torch.__version__))
        arms = ("clean_only",) if args.clean_control else ARMS
        for arm in arms:
            train_one(cfg, data, args.seed, arm, plan, common, directory / arm)
            torch.cuda.empty_cache()
    print(f"Finished both arms for {args.seed}", flush=True)


if __name__ == "__main__":
    main()
