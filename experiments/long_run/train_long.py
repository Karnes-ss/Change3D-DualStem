"""Longer matched Change3D training with and without one-sided degraded inputs.

All arms share the initialisation, tile order and upstream augmentations (python `random`); the
degradation plan comes from a separate numpy generator, so only the inputs differ:
- original: clean pairs only;
- mixed: half of the pairs have one date replaced by a 2x or 4x low-resolution version;
- diverse: the same pairs and dates as mixed, but degraded by a random blur/resize/noise/JPEG
  chain (degradations.CHAIN) drawn from a third generator.
Validation runs at fixed steps on clean and one-sided low-resolution views; test data is never read.
"""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from data.transforms import BCDTransforms
from degradations import CHAIN, lower_resolution, random_chain
from model.trainer import Trainer
from model.utils import BCEDiceLoss
from reproduce_bcd import batch, metrics, sorted_dataset, write_json


ARMS = ("original", "mixed", "diverse")
# view: (low-resolution input slot, factor); slot 1 is the earlier date, 2 the later one, 0 none
VIEWS = {"clean": (0, 1), "old_2x": (1, 2), "new_2x": (2, 2), "old_4x": (1, 4), "new_4x": (2, 4)}
CONDITIONS = ((1, 2), (2, 2), (1, 4), (2, 4))
TRAINING_DEGRADATION = {
    "original": "none",
    "mixed": "per pair, clean with p=0.5, else one of old/new x 2x/4x area downsampling uniformly",
    "diverse": f"same clean/degraded pairs and dates as mixed; degraded date gets a random chain {CHAIN}",
}


def draw_plan(rng, size):
    """Half the pairs stay clean; the rest get one of the four one-sided conditions uniformly."""
    return [(0, 1) if rng.random() < .5 else CONDITIONS[int(rng.integers(len(CONDITIONS)))] for _ in range(size)]


def degrade(pre, post, plan, chain_rng=None):
    """Lower one date per planned pair; with chain_rng, use a random chain instead of the planned ratio."""
    chains = []
    for i, (slot, ratio) in enumerate(plan):
        if slot == 0:
            continue
        side = pre if slot == 1 else post
        if chain_rng is None:
            side[i:i + 1] = lower_resolution(side[i:i + 1], ratio)
        else:
            side[i:i + 1], params = random_chain(side[i:i + 1], chain_rng)
            chains.append(params)
    return pre, post, chains


@torch.no_grad()
def evaluate_views(model, data, args, step):
    model.eval()
    counts = {view: np.zeros(4, dtype=np.int64) for view in VIEWS}
    start = time.perf_counter()
    for offset in range(0, len(data), args.eval_batch_size):
        ids = list(range(offset, min(offset + args.eval_batch_size, len(data))))
        pre, post, target = batch(data, ids, args.device)
        truth = target.long().flatten() * 2
        low = {r: (lower_resolution(pre, r), lower_resolution(post, r)) for r in (2, 4)}
        for view, (slot, ratio) in VIEWS.items():
            a = low[ratio][0] if slot == 1 else pre
            b = low[ratio][1] if slot == 2 else post
            predicted = (model.update_bcd(a, b) > .5).long().flatten()
            counts[view] += torch.bincount(truth + predicted, minlength=4).cpu().numpy()
    model.train()
    row = dict(step=step, split="val", pairs=len(data), seconds=time.perf_counter() - start)
    row.update({view: metrics(cm.reshape(2, 2)) for view, cm in counts.items()})
    print(json.dumps({"step": step, **{v: round(100 * row[v]["F1"], 2) for v in VIEWS}}), flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--file-root", type=Path, required=True)
    p.add_argument("--pretrained", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=2500)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--val-limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=20261126)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--resume", action="store_true", help="continue from OUTPUT/latest.pth")
    args = p.parse_args()
    if min(args.steps, args.batch_size, args.eval_every, args.save_every) <= 0:
        p.error("steps, batch-size, eval-every and save-every must be positive")
    if not Path(args.pretrained).is_file():
        raise FileNotFoundError(args.pretrained)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable; inspect the environment before training")
    args.device = "cuda:0"
    args.dataset, args.num_perception_frame, args.num_class = "LEVIR-CD", 1, 1
    args.in_height = args.in_width = 256
    args.output.mkdir(parents=True, exist_ok=True)
    latest = args.output / "latest.pth"
    if (args.output / "config.json").exists() and not args.resume:
        raise FileExistsError("Use a new output directory or pass --resume")
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    train_transform, val_transform = BCDTransforms.get_transform_pipelines(args)
    train_data = sorted_dataset(args.file_root, "train", train_transform, args.train_limit)
    val_data = sorted_dataset(args.file_root, "val", val_transform, args.val_limit)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "resume"}
    config.update(torch_version=torch.__version__, gpu=torch.cuda.get_device_name(),
                  train_pairs=len(train_data), val_pairs=len(val_data), views=VIEWS,
                  upstream_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  training_degradation=TRAINING_DEGRADATION[args.arm] +
                  "; applied after upstream transforms (which may exchange the dates)")
    if not args.resume:
        write_json(args.output / "config.json", config)
    model = Trainer(args).to(args.device).float()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(.9, .99), eps=1e-8, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(args.seed)
    degradation = np.random.default_rng(args.seed + 7)
    chain_rng = np.random.default_rng(args.seed + 11)
    order, cursor, start_step = [], 0, 0
    if args.resume:
        ckpt = torch.load(latest, map_location="cpu")
        saved = json.loads((args.output / "config.json").read_text(encoding="utf-8"))
        for key in ("arm", "steps", "batch_size", "lr", "seed", "train_pairs", "val_pairs", "file_root", "eval_every"):
            if saved.get(key) != config.get(key):
                raise ValueError(f"Resume config mismatch for {key}: {saved.get(key)!r} != {config.get(key)!r}")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step, order, cursor = ckpt["step"], ckpt["order"], ckpt["cursor"]
        generator.set_state(ckpt["generator"])
        degradation.bit_generator.state = ckpt["degradation_rng"]
        if "chain_rng" in ckpt:
            chain_rng.bit_generator.state = ckpt["chain_rng"]
        random.setstate(ckpt["python_rng"])
        np.random.set_state(ckpt["numpy_rng"])
        torch.set_rng_state(ckpt["torch_rng"])
        torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
        print(f"Resuming {args.arm} at step {start_step}/{args.steps}", flush=True)
    history = args.output / "history.jsonl"
    torch.cuda.reset_peak_memory_stats()
    wall = time.perf_counter()
    losses, seen = [], {f"{s}_{r}": 0 for s, r in ((0, 1),) + CONDITIONS}
    chain_steps = {"blur": 0, "resize": 0, "noise": 0, "jpeg": 0}
    for step in range(start_step + 1, args.steps + 1):
        model.train()
        if cursor >= len(order):
            order = torch.randperm(len(train_data), generator=generator).tolist()
            cursor = 0
        ids = order[cursor:cursor + args.batch_size]
        cursor += len(ids)
        pre, post, target = batch(train_data, ids, args.device)
        # Drawn in every arm so the generator stays aligned; original ignores it, diverse keeps
        # the planned pairs and dates but replaces the 2x/4x ratio with a random chain.
        plan = draw_plan(degradation, len(ids))
        if args.arm != "original":
            pre, post, chains = degrade(pre, post, plan, chain_rng if args.arm == "diverse" else None)
            for slot, ratio in plan:
                seen[f"{slot}_{ratio}"] += 1
            for params in chains:
                for name in chain_steps:
                    chain_steps[name] += name in params
        lr = args.lr * (1 - (step - 1) / args.steps) ** .9
        if step <= 200:
            lr = args.lr * (.1 + .9 * step / 200)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss = BCEDiceLoss(model.update_bcd(pre, post).float(), target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if step == 1 or step % args.log_every == 0:
            record = dict(step=step, train_loss=float(np.mean(losses)), lr=lr,
                          elapsed_seconds=time.perf_counter() - wall,
                          peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
                          degraded_this_session=dict(seen), chain_steps_this_session=dict(chain_steps))
            print(json.dumps(record), flush=True)
            with history.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            losses.clear()
        if step % args.eval_every == 0 or step == args.steps:
            row = evaluate_views(model, val_data, args, step)
            with history.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            torch.save(model.state_dict(), args.output / f"step_{step:05d}.pth")
        if step % args.save_every == 0 or step % args.eval_every == 0 or step == args.steps:
            state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step, order=order,
                         cursor=cursor, generator=generator.get_state(), degradation_rng=degradation.bit_generator.state,
                         chain_rng=chain_rng.bit_generator.state,
                         python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                         torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
            torch.save(state, args.output / "latest.tmp")
            (args.output / "latest.tmp").replace(latest)
    write_json(args.output / "result.json", dict(status="completed", step=args.steps, test_evaluated=False,
                                                 session_seconds=time.perf_counter() - wall, config=config))
    print("Training complete.", flush=True)


if __name__ == "__main__":
    main()
