"""Train the probability-consistency control D against a frozen B/C schedule."""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import train_pair as pair  # Sets the same thread and CUDA environment before torch import.
import numpy as np
import torch
import torch.nn.functional as F


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def yield_requested():
    path = os.environ.get("BC_YIELD_FILE")
    return bool(path and Path(path).is_file())


def seed_step(step, device):
    torch.random.default_generator.manual_seed(pair.SEED + step)
    if device.type == "cuda":
        torch.cuda.manual_seed(pair.SEED + step)


def output_distance(clean, moved):
    # update_bcd returns post-sigmoid probabilities, already cropped by pair.fwd.
    return F.mse_loss(moved, clean.detach())


def quantiles(values):
    if not values:
        return None
    return dict(zip(("q25", "median", "q75"), map(float, np.quantile(values, [.25, .5, .75]))))


def energy_summary(rows, weight):
    c = [r["weighted_feature_grad_norm"] for r in rows]
    d = [r["unit_output_grad_norm"] for r in rows]
    c_energy = math.fsum(g * g for g in c)
    d_energy = math.fsum(g * g for g in d)
    return {
        "n": len(rows),
        "nonzero_weighted_feature_gradients": sum(g > 0 for g in c),
        "nonzero_unit_output_gradients": sum(g > 0 for g in d),
        "sum_squared_weighted_feature_grad_norm": c_energy,
        "sum_squared_unit_output_grad_norm": d_energy,
        "sum_squared_weighted_output_grad_norm": weight ** 2 * d_energy,
        "matched_energy_ratio": weight ** 2 * d_energy / c_energy if c_energy else None,
        "weighted_feature_grad_norm_quantiles": quantiles(c),
        "unit_output_grad_norm_quantiles": quantiles(d),
        "feature_to_unit_output_grad_norm_ratio_quantiles": quantiles(
            [cg / dg for cg, dg in zip(c, d) if dg > 0]),
    }


def calibration(model, train, plan, device, captured, directory, settings):
    final = directory / "calibration.json"
    partial = directory / "calibration_progress.json"
    path = final if final.is_file() else partial
    rows = []
    if path.is_file():
        old = read_json(path)
        if old["settings"] != settings:
            raise ValueError("Existing D calibration refers to a different protocol")
        rows = old["rows"]
        if len(rows) > pair.PROBE_STEPS or any(
            row["step"] != i + 1 or any(row[k] != v for k, v in plan[i].items())
            for i, row in enumerate(rows)
        ):
            raise ValueError("Invalid saved calibration schedule")
        if path == final and len(rows) != pair.PROBE_STEPS:
            raise ValueError("Incomplete final calibration")
    buffers = [(b, b.detach().clone()) for b in model.buffers()]
    probe = model.encoder.fc[1][0].weight
    try:
        for i in range(len(rows), pair.PROBE_STEPS):
            if yield_requested():
                raise SystemExit(75)
            with torch.no_grad():
                for b, initial in buffers:
                    b.copy_(initial)
            seed_step(i + 1, device)
            a, b, shifted, _, count = pair.load_views(train, plan[i], device)
            # Preserve train-mode modules and both views' random draws; the clean target is detached.
            with torch.no_grad():
                clean, clean_feature = pair.fwd(model, a, b, captured)
            moved, moved_feature = pair.fwd(model, a, shifted, captured)
            feature_loss = pair.perception_distance(clean_feature, moved_feature)
            output_loss = output_distance(clean, moved)
            cg = torch.autograd.grad(pair.WEIGHT * feature_loss, probe, retain_graph=True)[0].norm().item()
            dg = torch.autograd.grad(output_loss, probe)[0].norm().item()
            if not all(math.isfinite(v) for v in (cg, dg, feature_loss.item(), output_loss.item())):
                raise FloatingPointError(f"Nonfinite calibration at training sample {i + 1}")
            rows.append({"step": i + 1, **plan[i], "changed_pixels_scored": count,
                         "feature_consistency_raw": feature_loss.item(), "output_mse_raw": output_loss.item(),
                         "weighted_feature_grad_norm": cg, "unit_output_grad_norm": dg,
                         "feature_to_unit_output_grad_norm_ratio": cg / dg if dg else None})
            del clean, clean_feature, moved, moved_feature, feature_loss, output_loss
            pair.atomic_json(partial, {"settings": settings, "rows": rows})
    finally:
        with torch.no_grad():
            for b, initial in buffers:
                b.copy_(initial)
    initial = energy_summary(rows, 1.)
    c_energy = initial["sum_squared_weighted_feature_grad_norm"]
    d_energy = initial["sum_squared_unit_output_grad_norm"]
    if not all(math.isfinite(v) and v > 0 for v in (c_energy, d_energy)):
        raise FloatingPointError(f"Cannot match calibration gradient energies C={c_energy}, D={d_energy}")
    weight = math.sqrt(c_energy / d_energy)
    if not (math.isfinite(weight) and weight > 0):
        raise FloatingPointError(f"Invalid calibrated D weight {weight}")
    data = {"settings": settings, "output_weight": weight, "summary": energy_summary(rows, weight),
            "groups": {label: energy_summary([r for r in rows if (r["changed_pixels_scored"] > 0) == positive], weight)
                       for label, positive in (("has_change", True), ("no_change", False))},
            "rows": rows}
    pair.verify_or_write(final, data)
    print(f"D train-only calibration: output weight {weight:.9g}, samples {len(rows)}", flush=True)
    return weight


def step_once(model, optimizer, objective, views, step, captured, device, weight):
    seed_step(step, device)
    a, b, shifted, y, count = views
    optimizer.zero_grad(set_to_none=True)
    clean_mask, feature = pair.fwd(model, a, b, captured)
    clean_ref = clean_mask.detach()
    clean_feature = feature.detach() if step == 1 else None
    clean_loss = objective(clean_mask, y)
    clean_value = clean_loss.item()
    (.5 * clean_loss).backward()
    del clean_mask, feature, clean_loss
    moved_mask, moved_feature = pair.fwd(model, a, shifted, captured)
    moved_loss = objective(moved_mask, y)
    distance = output_distance(clean_ref, moved_mask)
    extra_loss = weight * distance
    training_loss = .5 * moved_loss + extra_loss
    row = {"clean_supervised": clean_value, "shifted_supervised": moved_loss.item(),
           "output_mse_raw": distance.item(), "output_mse_weighted": extra_loss.item(),
           "total": .5 * clean_value + training_loss.item(), "changed_pixels_scored": count}
    if step == 1:
        with torch.no_grad():
            row["feature_consistency"] = pair.perception_distance(clean_feature, moved_feature).item()
    if not all(math.isfinite(v) for v in row.values()):
        raise FloatingPointError(f"Nonfinite D losses at step {step}: {row}")
    probe = model.encoder.fc[1][0].weight
    if step <= pair.PROBE_STEPS:
        extra = torch.autograd.grad(extra_loss, probe, retain_graph=True)[0].detach()
    training_loss.backward()
    if step <= pair.PROBE_STEPS:
        supervised = (probe.grad.detach() - extra).norm().item()
        extra_norm = extra.norm().item()
        if not all(math.isfinite(v) for v in (supervised, extra_norm)):
            raise FloatingPointError(f"Nonfinite D gradient at step {step}")
        row.update(supervised_gradient_norm=supervised, extra_gradient_norm=extra_norm,
                   gradient_ratio=extra_norm / supervised if supervised else None)
    optimizer.step()
    return row


def verify_first(row, out, directory):
    diffs = {}
    for arm in ("B", "C"):
        ref = read_json(out / arm / "first_step.json")
        for key in ("step", "tile", "dx", "dy", "changed_pixels_scored"):
            if row[key] != ref[key]:
                raise ValueError(f"First-step {key} differs from {arm}")
        values = ("clean_supervised", "shifted_supervised", "feature_consistency", "supervised_gradient_norm")
        diffs[arm] = {k: abs(row[k] - ref[k]) for k in values}
        for key in values:
            if not math.isclose(row[key], ref[key], rel_tol=5e-5, abs_tol=2e-6):
                raise ValueError(f"First-step {key} differs from {arm}: {row[key]} vs {ref[key]}")
    pair.atomic_json(directory / "first_step_check.json",
                     {"first_step_inputs_and_initial_losses_match": True, "absolute_differences": diffs})


def run(args, directory):
    src = read_json(args.protocol)
    shared = read_json(args.out / "training_protocol.json")
    plan = read_json(args.out / "schedule.json")
    digest = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    checkpoint = Path(src["checkpoint"])
    start_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    expected = dict(dataset=src["dataset"], split="train", device=args.device, steps=pair.STEPS, seed=pair.SEED,
                    crop_margin=pair.MARGIN, weight_C=pair.WEIGHT, lr=pair.LR, batch_size=1, precision="FP32",
                    gradient_probe_steps=pair.PROBE_STEPS, gradient_probe="encoder.fc.1.0.weight",
                    schedule_sha256=digest, checkpoint_sha256=start_hash, initial_checkpoint=str(checkpoint),
                    torch=str(torch.__version__))
    if any(shared.get(k) != v for k, v in expected.items()) or len(plan) != pair.STEPS or start_hash != src["checkpoint_sha256"]:
        raise ValueError("D inputs differ from the frozen B/C experiment")
    train = Path(shared["dataset"]) / "train"
    settings = dict(shared=shared, arm="D", calibration="fixed initial model; reset buffers for each calibration sample",
                    sample_rule="first 32 one-based training steps in the shared schedule", clean_target="detach",
                    output_distance="continuous post-sigmoid mean squared error over valid crop",
                    weight_rule="sqrt(sum of squared 0.1-weighted C probe norms / sum of squared unit D probe norms)")
    pair.verify_or_write(directory / "training_protocol.json", settings)
    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    seed_step(0, device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    random.seed(pair.SEED)
    np.random.seed(pair.SEED)
    sys.path.insert(0, src["repo"])
    from model.trainer import Trainer
    from model.utils import BCEDiceLoss
    cfg = SimpleNamespace(dataset="LEVIR-CD", num_perception_frame=1, num_class=1,
                          in_height=256, in_width=256, device=str(device), pretrained=src["backbone"])
    model = Trainer(cfg).to(device).float()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
    model.train()
    captured = []
    hook = model.encoder.register_forward_hook(lambda _module, _inputs, output: captured.append(output[1][0]))
    latest = directory / "latest.pth"
    try:
        weight = calibration(model, train, plan, device, captured, directory, settings)
        protocol = dict(settings, output_weight=weight)
        optimizer = torch.optim.Adam(model.parameters(), lr=pair.LR, betas=(.9, .99), eps=1e-8,
                                     weight_decay=1e-4, foreach=False)
        rows = []
        if latest.is_file():
            state = torch.load(latest, map_location="cpu")
            if (state["arm"] != "D" or state["protocol"] != protocol or
                    state["step"] != len(state["rows"]) or not 1 <= state["step"] <= pair.STEPS):
                raise ValueError("Incompatible D training checkpoint")
            model.load_state_dict(state["model"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
            rows = state["rows"]
            del state
            verify_first(rows[0], args.out, directory)
        if yield_requested():
            raise SystemExit(75)
        for index in range(len(rows), pair.STEPS):
            step = index + 1
            rec = plan[index]
            start = time.perf_counter()
            values = step_once(model, optimizer, BCEDiceLoss, pair.load_views(train, rec, device),
                               step, captured, device, weight)
            row = {"step": step, **rec, **values, "elapsed_s": time.perf_counter() - start}
            if step == 1:
                verify_first(row, args.out, directory)
                pair.atomic_json(directory / "first_step.json", row)
            rows.append(row)
            yielding = step < pair.STEPS and yield_requested()
            if step == 1 or step % pair.CHECKPOINT_INTERVAL == 0 or step == pair.STEPS or yielding:
                pair.atomic_torch(latest, {"arm": "D", "step": step, "protocol": protocol,
                                           "model": model.state_dict(), "optimizer": optimizer.state_dict(), "rows": rows})
                pair.atomic_json(directory / "history.json", rows)
                print(f"D {step}/{pair.STEPS} loss={row['total']:.5f} last_step={row['elapsed_s']:.2f}s", flush=True)
                if yielding:
                    raise SystemExit(75)
    finally:
        hook.remove()
    if len(rows) != pair.STEPS or not all(torch.isfinite(p).all().item() for p in model.parameters()):
        raise FloatingPointError("Invalid D final model")
    pair.atomic_torch(directory / "final.pth", model.state_dict())
    pair.atomic_json(directory / "complete.json", {"arm": "D", "steps": len(rows), "final": "final.pth",
                                                  "initial_sha256": start_hash, "schedule_sha256": digest,
                                                  "output_weight": weight})
    print("D training complete.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["D"], default="D")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--out", type=Path, default=pair.HERE / "run")
    parser.add_argument("--protocol", type=Path, default=pair.HERE.parent / "full_shift" / "protocol.json")
    args = parser.parse_args()
    if yield_requested():
        raise SystemExit(75)
    args.out = args.out.resolve()
    directory = args.out / "D"
    directory.mkdir(parents=True, exist_ok=True)
    with pair.run_lock(directory):
        run(args, directory)


if __name__ == "__main__":
    main()
