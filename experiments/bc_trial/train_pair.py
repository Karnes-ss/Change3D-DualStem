"""Continue one arm of the paired LEVIR-CD perception-frame training trial."""
import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
SEED = 20261123
STEPS = 1000
MARGIN = 16
WEIGHT = 0.1
LR = 2e-4
PROBE_STEPS = 32
CHECKPOINT_INTERVAL = 25

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  NUMEXPR_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def atomic_json(path, value):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def atomic_torch(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def verify_or_write(path, data):
    if path.exists():
        if json.loads(path.read_text(encoding="utf8")) != data:
            raise ValueError(f"The existing trial settings differ: {path}. Use another output directory.")
    else:
        atomic_json(path, data)


@contextlib.contextmanager
def run_lock(directory):
    """Guard against two writers in one arm; the OS releases the lock on process exit."""
    with (directory / "worker.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def schedule(train):
    names = sorted(p.name for p in (train / "label").glob("*.png"))
    assert len(names) == 7120, f"Training split has {len(names)} tiles"
    rng = random.Random(SEED)
    # Distribute 16 signed shifts almost evenly over the 1,000 sampled images.
    shifts = [(dx * n, dy * n)
              for n in (1, 2, 3, 4) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    shifts = (shifts * (STEPS // 16)) + rng.sample(shifts, STEPS % 16)
    rng.shuffle(shifts)
    return [{"tile": name, "dx": dx, "dy": dy}
            for name, (dx, dy) in zip(rng.sample(names, STEPS), shifts)]


def rgb(path):
    with Image.open(path) as im:
        data = np.array(im.convert("RGB"))
    assert data.shape == (256, 256, 3)
    return torch.from_numpy(data).permute(2, 0, 1)[None].float().div_(255).sub_(.5).div_(.5)


def load_views(train, record, device):
    name, dx, dy = record["tile"], record["dx"], record["dy"]
    a, b = rgb(train / "t1" / name), rgb(train / "t2" / name)
    padded = F.pad(b, (4, 4, 4, 4), mode="reflect")
    shifted = padded[:, :, 4-dy:260-dy, 4-dx:260-dx].contiguous()
    with Image.open(train / "label" / name) as im:
        gt = np.array(im.convert("L")) > 0
    assert gt.shape == (256, 256)
    gt = gt[MARGIN:-MARGIN, MARGIN:-MARGIN]
    y = torch.from_numpy(gt.copy())[None, None].float()
    return a.to(device), b.to(device), shifted.to(device), y.to(device), int(gt.sum())


def perception_distance(clean, moved):
    height, width = moved.shape[-2:]
    my, mx = height * MARGIN // 256, width * MARGIN // 256
    assert clean.shape == moved.shape and height*MARGIN % 256 == 0 and width*MARGIN % 256 == 0
    a = F.normalize(clean.detach()[:, :, my:-my, mx:-mx], dim=1, eps=1e-8)
    b = F.normalize(moved[:, :, my:-my, mx:-mx], dim=1, eps=1e-8)
    return .5 * (a - b).square().sum(dim=1).mean()


def fwd(model, a, b, captured):
    mask = model.update_bcd(a, b)
    assert len(captured) == 1 and mask.shape == (1, 1, 256, 256)
    return mask[:, :, MARGIN:-MARGIN, MARGIN:-MARGIN], captured.pop()


def step_once(model, optimizer, objective, views, arm, step, captured, device):
    # Stochastic layers use the same random stream for B and C even after resuming.
    torch.random.default_generator.manual_seed(SEED + step)
    if device.type == "cuda":
        torch.cuda.manual_seed(SEED + step)
    a, b, shifted, y, gt_count = views
    optimizer.zero_grad(set_to_none=True)
    clean_mask, feature = fwd(model, a, b, captured)
    clean_ref = feature.detach()
    clean_loss = objective(clean_mask, y)
    clean_value = clean_loss.item()
    (.5 * clean_loss).backward()
    del clean_mask, feature, clean_loss

    moved_mask, moved_features = fwd(model, a, shifted, captured)
    moved_loss = objective(moved_mask, y)
    if arm == "B":
        # This branch measures the same distance for logging without building a new graph.
        with torch.no_grad():
            distance = perception_distance(clean_ref, moved_features)
        training_loss = .5 * moved_loss
    else:
        distance = perception_distance(clean_ref, moved_features)
        training_loss = .5 * moved_loss + WEIGHT * distance
    row = {"clean_supervised": clean_value, "shifted_supervised": moved_loss.item(),
           "feature_consistency": distance.item(), "total": .5 * clean_value + training_loss.item(),
           "changed_pixels_scored": gt_count}
    if not all(math.isfinite(x) for x in row.values()):
        raise FloatingPointError(f"Nonfinite loss at step {step}: {row}")

    probe = model.encoder.fc[1][0].weight
    if step <= PROBE_STEPS and arm == "C":
        extra = torch.autograd.grad(WEIGHT * distance, probe, retain_graph=True)[0].detach()
    training_loss.backward()
    if step <= PROBE_STEPS:
        have = probe.grad.detach()
        if arm == "C":
            supervised = (have - extra).norm().item()
            extra_norm = extra.norm().item()
        else:
            supervised, extra_norm = have.norm().item(), 0.0
        ratio = extra_norm/supervised if supervised > 0 else None
        row.update(supervised_gradient_norm=supervised, extra_gradient_norm=extra_norm, gradient_ratio=ratio)
        if not math.isfinite(supervised) or not math.isfinite(extra_norm):
            raise FloatingPointError(f"Nonfinite gradient at step {step}")
    optimizer.step()
    return row


def compare_first(arm, row, out):
    # Comparing all three pre-update values catches mismatches in the two forward passes.
    other_arm = "C" if arm == "B" else "B"
    ref = out / other_arm / "first_step.json"
    if not ref.is_file():
        return
    previous = json.loads(ref.read_text(encoding="utf8"))
    for key in ("tile", "dx", "dy", "changed_pixels_scored"):
        assert row[key] == previous[key], f"Arms differ on first-step {key}"
    differences = {k: abs(row[k] - previous[k]) for k in
                   ("clean_supervised", "shifted_supervised", "feature_consistency", "supervised_gradient_norm")}
    for k, diff in differences.items():
        if not math.isclose(row[k], previous[k], rel_tol=5e-5, abs_tol=2e-6):
            raise RuntimeError(f"Initial pre-update {k} differs between arms: {diff}")
    atomic_json(out / "pair_check.json", {"first_step_inputs_and_initial_losses_match": True,
                                        "absolute_differences": differences})


def run(args, directory):
    src = json.loads(args.protocol.read_text(encoding="utf8"))
    train = Path(src["dataset"]) / "train"
    plan = schedule(train)
    digest = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    checkpoint = Path(src["checkpoint"])
    start_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert start_hash == src["checkpoint_sha256"]
    protocol = dict(dataset=src["dataset"], split="train", steps=STEPS, batch_size=1,
                    seed=SEED, schedule_sha256=digest, initial_checkpoint=str(checkpoint),
                    checkpoint_sha256=start_hash, clean_and_shifted_supervision=True,
                    independent_translation_of_t2=True, other_image_augmentation=False,
                    crop_margin=MARGIN, stage_index=1, weight_C=WEIGHT, lr=LR,
                    optimizer="fresh Adam beta1=0.9 beta2=0.99 epsilon=1e-8 weight_decay=1e-4",
                    gradient_probe="encoder.fc.1.0.weight", gradient_probe_steps=PROBE_STEPS,
                    device=args.device, precision="FP32", torch=str(torch.__version__),
                    seed_per_step="base_seed + one_based_step", fixed_final_step=True)
    with run_lock(args.out):
        verify_or_write(args.out / "schedule.json", plan)
        verify_or_write(args.out / "training_protocol.json", protocol)
    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.random.default_generator.manual_seed(SEED)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was selected but is unavailable")
        torch.cuda.manual_seed(SEED)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    random.seed(SEED)
    np.random.seed(SEED)
    sys.path.insert(0, src["repo"])
    from model.trainer import Trainer
    from model.utils import BCEDiceLoss
    cfg = SimpleNamespace(dataset="LEVIR-CD", num_perception_frame=1, num_class=1,
                          in_height=256, in_width=256, device=str(device), pretrained=src["backbone"])
    model = Trainer(cfg).to(device).float()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, betas=(.9, .99), eps=1e-8,
                                 weight_decay=1e-4, foreach=False)
    latest = directory / "latest.pth"
    rows = []
    if latest.is_file():
        state = torch.load(latest, map_location="cpu")
        assert state["protocol"] == protocol and state["arm"] == args.arm
        assert state["step"] == len(state["rows"]) <= STEPS
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        rows = state["rows"]
        del state
    else:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
    model.train()
    captured = []
    def capture(_module, _inputs, output):
        captured.append(output[1][0])
    hook = model.encoder.register_forward_hook(capture)
    print(f"Starting {args.arm} on {device}, {len(rows)}/{STEPS} durable steps", flush=True)
    try:
        if rows:
            compare_first(args.arm, rows[0], args.out)
        for index in range(len(rows), STEPS):
            step = index + 1
            rec = plan[index]
            start = time.perf_counter()
            values = step_once(model, optimizer, BCEDiceLoss, load_views(train, rec, device),
                               args.arm, step, captured, device)
            row = {"step": step, **rec, **values, "elapsed_s": time.perf_counter() - start}
            rows.append(row)
            if step == 1:
                compare_first(args.arm, row, args.out)
                atomic_json(directory / "first_step.json", row)
            yield_path = os.environ.get("BC_YIELD_FILE")
            yielding = step < STEPS and yield_path and Path(yield_path).is_file()
            if step == 1 or step % CHECKPOINT_INTERVAL == 0 or step == STEPS or yielding:
                snapshot = {"arm": args.arm, "step": step, "protocol": protocol,
                            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "rows": rows}
                atomic_torch(latest, snapshot)
                del snapshot
                atomic_json(directory / "history.json", rows)
                print(f"{args.arm} {step}/{STEPS} loss={row['total']:.5f} last_step={row['elapsed_s']:.2f}s", flush=True)
                if yielding:
                    print(f"Cooperative yield at step {step}; checkpoint is durable.", flush=True)
                    raise SystemExit(75)
    finally:
        hook.remove()
    assert len(rows) == STEPS
    assert all(torch.isfinite(p).all().item() for p in model.parameters())
    atomic_json(directory / "history.json", rows)
    atomic_torch(directory / "final.pth", model.state_dict())
    atomic_json(directory / "complete.json", {"arm": args.arm, "steps": len(rows),
                                             "final": "final.pth", "initial_sha256": start_hash,
                                             "schedule_sha256": digest})
    print(f"{args.arm} training complete.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--arm", choices=["B", "C"], required=True)
    parser.add_argument("--out", type=Path, default=HERE/"run")
    parser.add_argument("--protocol", type=Path, default=HERE.parent/"full_shift"/"protocol.json")
    args = parser.parse_args()
    requested_yield = os.environ.get("BC_YIELD_FILE")
    if requested_yield and Path(requested_yield).is_file():
        raise SystemExit(75)
    args.out = args.out.resolve()
    directory = args.out / args.arm
    directory.mkdir(parents=True, exist_ok=True)
    with run_lock(directory):
        run(args, directory)


if __name__ == "__main__":
    main()
