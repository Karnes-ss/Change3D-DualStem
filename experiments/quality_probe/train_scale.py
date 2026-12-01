"""Matched Change3D continuations for the LEVIR-CD cross-resolution experiment."""
import argparse
import hashlib
import math
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

from train_resolution import (HERE, SEEDS, atomic_json, atomic_torch, check_gpu, load_model,
                              lower_resolution, run_lock, settings, setup, sha, verify_or_write)
from score_resolution import read
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


RUN = HERE / "scale_trial"
ARMS = ("original", "mixed", "detail")
STEPS = 1000
SLOTS = ((0, 1), (1, 2), (2, 2), (1, 4), (2, 4))
VIEWS = {"clean": (0, 1), "old_2x": (1, 2), "new_2x": (2, 2),
         "old_4x": (1, 4), "new_4x": (2, 4)}
DESIGN = {
    "split": "train for updates, val for evaluation",
    "arms": list(ARMS), "seeds": list(SEEDS), "steps": STEPS, "batch_size": 1,
    "initial": "identical local 1000-step checkpoint trained with original BCDTransforms",
    "data": "one fixed list of 1000 distinct training tiles for each seed, same list and original augmentations in all arms",
    "transforms": "upstream BCDTransforms: normalize, resize, random crop-resize, flips, temporal exchange, tensor",
    "training_degradation": "after upstream transforms, 500 clean and 125 per input slot and factor (2 or 4); original always clean",
    "sampling": "non-overlapping pixel area averages, bilinear return to 256 x 256, align_corners=False",
    "intervention": "shallow stages 0 and 1 add a zero-initialized correction to the original absolute temporal feature difference enhancement",
    "detail": "known low-resolution input slot and ratio; sharp-feature Gaussian smoothing with sigma=sqrt(r^2-1)/(2*stage_stride) in feature pixels; coarse-minus-native discrepancy and coarse-gated absolute detail residual, 1x1 projection",
    "optimizer": "fresh Adam(lr=0.0002, betas=(0.9,0.99), weight_decay=0.0001), FP32, official BCE+Dice",
    "endpoint": "last update, fixed threshold 0.5; validation 64 complete scenes / 1024 tiles, chronological order",
    "primary": "equal-weight average of the four changed-pixel micro-F1 scores (old/new x 2/4), detail minus mixed",
    "secondary": "per-condition F1, IoU, recall, precision; clean-image tradeoff; small component recall; false positives on unchanged tiles and scenes",
    "components": "8-connected components on reconstructed 1024x1024 scenes, one-to-one IoU>=0.5, small area<=256 pixels",
    "extra_control": "with the mixed weights, also downsample the sharper input to the known coarser scale (both_2x and both_4x)",
    "uncertainty": "10000 paired original-scene bootstrap draws with the same scenes for both fixed training seeds",
}


class ShallowComparison(nn.Module):
    def __init__(self, channels, stride):
        super().__init__()
        self.stride = stride
        self.gate = nn.Conv2d(channels, 1, 1)
        self.project = nn.Conv2d(2 * channels, channels, 1, bias=False)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        nn.init.zeros_(self.project.weight)
        for ratio in (2, 4):
            sigma = math.sqrt(ratio ** 2 - 1) / (2 * stride)
            radius = math.ceil(3 * sigma)
            coords = torch.arange(-radius, radius+1, dtype=torch.float32)
            weights = torch.softmax(-coords.square() / (2 * sigma ** 2), dim=0)
            kernel = weights.expand(channels, 1, 1, weights.numel()).contiguous()
            self.register_buffer(f"blur_{ratio}", kernel, persistent=False)

    def forward(self, sharp, coarse, ratio):
        kernel = getattr(self, f"blur_{ratio}")
        radius = kernel.shape[-1] // 2
        horiz = F.conv2d(F.pad(sharp, (radius, radius, 0, 0), mode="replicate"), kernel, groups=sharp.shape[1])
        smoothed = F.conv2d(F.pad(horiz, (0, 0, radius, radius), mode="replicate"),
                            kernel.transpose(2, 3).contiguous(), groups=sharp.shape[1])
        comparable = (smoothed - coarse).abs()
        native = (sharp - coarse).abs()
        detail = (sharp - smoothed).abs() * self.gate(comparable).sigmoid()
        return self.project(torch.cat((comparable - native, detail), dim=1))


class ScaleTrialModel(nn.Module):
    def __init__(self, base, use_detail):
        super().__init__()
        self.base = base
        self.refiners = nn.ModuleList()
        if use_detail:
            for channels, stride in zip(base.embed_dims[:2], (1, 2)):
                self.refiners.append(ShallowComparison(channels, stride))

    def forward(self, a, b, low_slot=0, ratio=1):
        if (low_slot, ratio) not in SLOTS:
            raise ValueError(f"Unsupported description of the input pair: {(low_slot, ratio)}")
        if low_slot == 0 or not self.refiners:
            return self.base.update_bcd(a, b)
        enc = self.base.encoder
        token = enc.perception_frames.expand(a.shape[0], -1, -1, -1, -1)
        video = torch.cat((a.unsqueeze(2), token, b.unsqueeze(2)), dim=2)
        levels = []
        for stage, fc in enumerate(enc.fc):
            video = enc.enhance(enc.x3d.blocks[stage](video), fc)
            if stage < len(self.refiners):
                pre, middle, post = video.unbind(dim=2)
                sharp, coarse = (post, pre) if low_slot == 1 else (pre, post)
                assert a.shape[-1] == sharp.shape[-1] * self.refiners[stage].stride
                correction = self.refiners[stage](sharp, coarse, ratio)
                video = torch.stack((pre, middle + correction, post), dim=2)
            levels.append(video[:, :, 1])
        return self.base.decoder(levels)


def apply_resolution(a, b, slot, ratio):
    if slot == 1:
        a = lower_resolution(a, ratio)
    elif slot == 2:
        b = lower_resolution(b, ratio)
    return a, b


def schedule(data, seed):
    old_plan = read(HERE / "resolution_trial" / str(seed) / "schedule.json")
    tiles = [row["tile"] for row in old_plan]
    assert len(tiles) == len(set(tiles)) == STEPS
    assert all((data / field / tile).is_file() for field in ("t1", "t2", "label") for tile in tiles)
    rng = random.Random(seed + 984)
    conditions = [SLOTS[0]] * 500 + list(SLOTS[1:]) * 125
    rng.shuffle(conditions)
    return [dict(tile=name, augment_seed=rng.randrange(2**32), low_slot=slot, ratio=ratio)
            for name, (slot, ratio) in zip(tiles, conditions)]


def training_pair(data, row, transform):
    pair = []
    for field in ("t1", "t2"):
        with Image.open(data / field / row["tile"]) as im:
            pair.append(np.asarray(im.convert("RGB")))
    with Image.open(data / "label" / row["tile"]) as im:
        label = np.asarray(im.convert("L"))
    random.seed(row["augment_seed"])
    image, target = transform(np.concatenate(pair, axis=2), label)
    assert image.shape == (6, 256, 256) and target.shape == (1, 256, 256)
    digest = hashlib.sha256(image.numpy().tobytes())
    digest.update(target.numpy().tobytes())
    a, b = image[None].cuda().split(3, dim=1)
    return a, b, target[None].to("cuda", dtype=torch.float32), digest.hexdigest()


def train_arm(cfg, data, seed, arm, plan, transform):
    from model.utils import BCEDiceLoss
    directory = RUN / str(seed) / arm
    directory.mkdir(parents=True, exist_ok=True)
    protocol = dict(arm=arm, seed=seed, design_sha256=sha(RUN / "design.json"),
                    schedule_sha256=sha(directory.parent / "schedule.json"),
                    initial_sha256=cfg["checkpoint_sha256"], torch_version=torch.__version__)
    verify_or_write(directory / "protocol.json", protocol)
    final, done = directory / "final.pth", directory / "complete.json"
    if done.exists():
        complete = read(done)
        assert complete["steps"] == STEPS and complete["sha256"] == sha(final)
        return
    torch.manual_seed(seed)
    model = ScaleTrialModel(load_model(cfg, cfg["checkpoint"]), arm == "detail").cuda().train()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4, betas=(.9, .99), weight_decay=1e-4, foreach=False)
    history = []
    latest = directory / "latest.pth"
    if latest.exists():
        state = torch.load(latest, map_location="cpu")
        assert state["protocol"] == protocol
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        del state
    print(f"Starting {seed} {arm} at {len(history)}/{STEPS}", flush=True)
    started = time.perf_counter()
    for index in range(len(history), STEPS):
        if index % 40 == 0:
            try:
                check_gpu()
            except RuntimeError as error:
                if "Yielding local GPU" in str(error) and len(history) % 100:
                    atomic_torch(latest, dict(protocol=protocol, model=model.state_dict(),
                                              optimizer=optimizer.state_dict(), history=history))
                raise
        row = plan[index]
        torch.manual_seed(seed + index + 1)
        a, b, mask, digest = training_pair(data, row, transform)
        slot, ratio = (0, 1) if arm == "original" else (row["low_slot"], row["ratio"])
        a, b = apply_resolution(a, b, slot, ratio)
        optimizer.zero_grad(set_to_none=True)
        loss = BCEDiceLoss(model(a, b, slot, ratio), mask)
        value = loss.item()
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite loss at {seed}/{arm}/{index+1}")
        loss.backward()
        optimizer.step()
        history.append([value, digest])
        if len(history) % 100 == 0:
            atomic_torch(latest, dict(protocol=protocol, model=model.state_dict(), optimizer=optimizer.state_dict(),
                                     history=history))
            print(f"{seed} {arm} {len(history)}/{STEPS} ({time.perf_counter()-started:.0f}s this session)", flush=True)
    assert all(torch.isfinite(p).all().item() for p in model.parameters())
    updated = []
    for block in model.refiners:
        left, right = block.project.weight.detach().chunk(2, dim=1)
        norms = [p.norm().item() for p in (left, right, block.gate.weight)]
        assert all(math.isfinite(n) and n > 0 for n in norms)
        updated.append(norms)
    atomic_torch(final, model.state_dict())
    atomic_json(directory / "history.json", history)
    atomic_json(done, dict(steps=STEPS, sha256=sha(final), finetuned_refiner_norms=updated,
                           new_parameters=sum(p.numel() for p in model.refiners.parameters())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    check_gpu(before=True)
    setup()
    cfg = settings()
    assert sha(Path(cfg["checkpoint"])) == cfg["checkpoint_sha256"]
    sys.path.insert(0, cfg["repo"])
    import cv2
    from data.transforms import BCDTransforms
    cv2.setNumThreads(1)
    transform, _ = BCDTransforms.get_transform_pipelines(SimpleNamespace(in_width=256, in_height=256))
    data = Path(cfg["dataset"]) / "train"
    RUN.mkdir(exist_ok=True)
    with run_lock(RUN):
        verify_or_write(RUN / "design.json", DESIGN)
        for seed in args.seeds:
            directory = RUN / str(seed)
            directory.mkdir(exist_ok=True)
            plan = schedule(data, seed)
            verify_or_write(directory / "schedule.json", plan)
            for arm in args.arms:
                train_arm(cfg, data, seed, arm, plan, transform)
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
