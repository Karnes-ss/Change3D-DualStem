"""Time a short, in-memory Change3D update with a frozen clean-image teacher."""
import copy
import hashlib
import json
import random
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from screen import check_gpu, lower_resolution, rgb
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


HERE = Path(__file__).resolve().parent
STEPS = 32
WARMUP = 8
SEED = 20261125
STAGE = 1
SCALE = 2


def pooled_feature(feature):
    pooled = F.avg_pool2d(feature, kernel_size=SCALE, stride=SCALE)
    return F.normalize(pooled, dim=1, eps=1e-8)


def main():
    check_gpu(before=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    settings = json.loads((HERE.parent / "full_shift" / "protocol.json").read_text(encoding="utf8"))
    sys.path.insert(0, settings["repo"])
    from model.trainer import Trainer
    from model.utils import BCEDiceLoss

    train = Path(settings["dataset"]) / "train"
    names = random.Random(SEED).sample(sorted(p.name for p in (train / "t1").glob("*.png")), STEPS)
    checkpoint = Path(settings["checkpoint"])
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == settings["checkpoint_sha256"]
    cfg = SimpleNamespace(dataset="LEVIR-CD", num_perception_frame=1, num_class=1,
                          in_height=256, in_width=256, device="cuda", pretrained=settings["backbone"])
    student = Trainer(cfg).float()
    student.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
    teacher = copy.deepcopy(student).requires_grad_(False).cuda().eval()
    student = student.cuda().train()
    optimizer = torch.optim.Adam(student.parameters(), lr=2e-4, betas=(.9, .99),
                                 weight_decay=1e-4, foreach=False)
    probe = student.encoder.fc[STAGE][0].weight
    before = probe.detach().clone()
    times = []
    losses = []
    torch.cuda.reset_peak_memory_stats()
    for i, name in enumerate(names):
        if i % 8 == 0:
            check_gpu()
        torch.cuda.synchronize()
        start = time.perf_counter()
        a = rgb(train / "t1" / name, "cuda")
        b = rgb(train / "t2" / name, "cuda")
        with Image.open(train / "label" / name) as image:
            mask = np.array(image.convert("L")) > 0
        label = torch.from_numpy(mask).to(device="cuda", dtype=torch.float32)[None, None]
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            target_feature = pooled_feature(teacher.encoder(a, b)[STAGE][0])
        features = [stage[0] for stage in student.encoder(a, lower_resolution(b, SCALE))]
        prediction = student.decoder(features)
        student_feature = pooled_feature(features[STAGE])
        assert target_feature.shape == student_feature.shape and prediction.shape == label.shape
        distance = .5 * (student_feature - target_feature).square().sum(dim=1).mean()
        loss = BCEDiceLoss(prediction, label) + .1 * distance
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        losses.append(loss.item())

    assert np.isfinite(losses).all() and (probe.detach() != before).any().item()
    assert all(p.grad is None for p in teacher.parameters())
    sample = times[WARMUP:]
    result = dict(gpu=torch.cuda.get_device_name(), steps=STEPS, warmup_steps=WARMUP, batch_size=1,
                  precision="FP32", split="train", seed=SEED, synthetic_scale=SCALE,
                  student_input="original first image + second image downsampled then resized",
                  teacher_input="two original images, frozen, encoder only", checkpoint_sha256=settings["checkpoint_sha256"],
                  stage_index=STAGE, pooled_feature_shape=list(student_feature.shape),
                  steps_with_finite_loss=len(losses), student_updated=True, teacher_frozen=True,
                  median_seconds=statistics.median(sample), mean_seconds=statistics.mean(sample),
                  p90_seconds=float(np.percentile(sample, 90)), total_step_seconds=sum(times),
                  elapsed_seconds=times, peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                  peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    path = HERE / "distillation_profile.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf8")
    tmp.replace(path)
    print(text, flush=True)


if __name__ == "__main__":
    main()
