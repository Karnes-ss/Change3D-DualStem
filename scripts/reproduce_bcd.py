"""Step-based BCD reproduction using the official model, transforms and loss.

Validation selects checkpoints. Test data is read only with --final-test.
Smaller batches/short runs are recorded explicitly and are not paper replication.
"""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image, ImageDraw
import torch
from data.dataset import BCDDataset
from data.transforms import BCDTransforms
from model.trainer import Trainer
from model.utils import BCEDiceLoss


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)


def sorted_dataset(root, split, transform, limit):
    data = BCDDataset(str(root), split, transform)
    order = sorted(range(len(data.file_list)), key=lambda i: data.file_list[i])
    # Fixed random subset avoids selecting adjacent patches from one original.
    if limit and limit < len(order):
        order = sorted(random.Random(2026).sample(order, limit))
    for key in ('file_list', 'pre_images', 'post_images', 'label_change'):
        values = getattr(data, key)
        setattr(data, key, [values[i] for i in order])
    return data


def batch(data, ids, device):
    samples = [data[int(i)] for i in ids]
    images = torch.stack([x[0] for x in samples]).to(device, dtype=torch.float32)
    masks = torch.stack([x[1] for x in samples]).to(device, dtype=torch.float32)
    if not torch.all((masks == 0) | (masks == 1)):
        raise ValueError('Labels must be binary after official transformations')
    return images[:, :3], images[:, 3:6], masks


def metrics(cm):
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    return {'F1': 2 * tp / max(2 * tp + fp + fn, 1),
            'IoU': tp / max(tp + fp + fn, 1),
            'precision': tp / max(tp + fp, 1), 'recall': tp / max(tp + fn, 1),
            'accuracy': (tp + tn) / max(int(cm.sum()), 1),
            'confusion_matrix': cm.tolist()}


def preview(pre, post, gt, prob, name, dest):
    mean = np.array(BCDTransforms.DEFAULT_MEAN[:3])
    std = np.array(BCDTransforms.DEFAULT_STD[:3])
    def rgb(x):
        arr = x.detach().cpu().numpy().transpose(1, 2, 0)
        return Image.fromarray(np.uint8(np.clip(arr * std + mean, 0, 1) * 255))
    target = gt.detach().cpu().numpy().squeeze().astype(bool)
    prediction = prob.detach().cpu().numpy().squeeze() > .5
    error = np.zeros((*target.shape, 3), dtype=np.uint8)
    error[target & prediction] = (255, 255, 255)
    error[~target & prediction] = (255, 50, 50)
    error[target & ~prediction] = (50, 150, 255)
    panels = [rgb(pre), rgb(post), Image.fromarray(target.astype('uint8') * 255).convert('RGB'),
              Image.fromarray(prediction.astype('uint8') * 255).convert('RGB'), Image.fromarray(error)]
    canvas = Image.new('RGB', (256 * 5, 282), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, (panel, title) in enumerate(zip(panels, ['T1', 'T2', 'Ground truth', 'Prediction', 'FP red / FN blue'])):
        canvas.paste(panel, (256 * i, 26))
        draw.text((256 * i + 5, 5), title, fill='black')
    dest.mkdir(parents=True, exist_ok=True)
    canvas.save(dest / name)


@torch.no_grad()
def evaluate(model, data, args, step, split):
    model.eval()
    cm = np.zeros((2, 2), dtype=np.int64)
    losses = []
    start = time.perf_counter()
    for offset in range(0, len(data), args.eval_batch_size):
        ids = list(range(offset, min(offset + args.eval_batch_size, len(data))))
        pre, post, target = batch(data, ids, args.device)
        with torch.cuda.amp.autocast(enabled=args.amp):
            pred = model.update_bcd(pre, post)
        loss = BCEDiceLoss(pred.float(), target)
        losses.extend([loss.item()] * len(ids))
        gt = target.long().flatten()
        labels = (pred > .5).long().flatten()
        cm += torch.bincount(gt * 2 + labels, minlength=4).reshape(2, 2).cpu().numpy()
        for j, idx in enumerate(ids):
            if idx < 6:
                preview(pre[j], post[j], target[j], pred[j], data.file_list[idx], args.output / f'{split}_samples_step_{step}')
        if offset and offset % 256 == 0:
            print(f'{split}: {offset}/{len(data)} patches', flush=True)
    result = dict(metrics(cm), loss=float(np.mean(losses)), pairs=len(data), seconds=time.perf_counter() - start, step=step, split=split)
    print(json.dumps(result), flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--file-root', type=Path, required=True)
    p.add_argument('--pretrained', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--eval-batch-size', type=int, default=1)
    p.add_argument('--eval-every', type=int, default=500)
    p.add_argument('--log-every', type=int, default=25)
    p.add_argument('--train-limit', type=int, default=0)
    p.add_argument('--val-limit', type=int, default=0)
    p.add_argument('--seed', type=int, default=16)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--amp', action='store_true')
    p.add_argument('--profile-only', action='store_true')
    p.add_argument('--profile-batches', type=int, nargs='+', default=[1, 2, 4])
    p.add_argument('--resume', type=Path)
    p.add_argument('--final-test', action='store_true')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--memory-fraction', type=float, default=1.0,
                   help='Maximum CUDA allocator fraction; useful for bounded batch-size probes')
    args = p.parse_args()
    if args.steps <= 0 or args.batch_size <= 0 or args.eval_every <= 0:
        p.error('steps, batch-size and eval-every must be positive')
    if not 0 < args.memory_fraction <= 1:
        p.error('memory-fraction must be in (0, 1]')
    if not Path(args.pretrained).is_file():
        raise FileNotFoundError(args.pretrained)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU unavailable; inspect the environment before training')
    if args.memory_fraction < 1:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device=0)
    args.device = 'cuda:0'
    args.dataset, args.num_perception_frame, args.num_class = 'LEVIR-CD', 1, 1
    args.in_height = args.in_width = 256
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'config.json').exists() and not args.resume:
        raise FileExistsError('Use a new output directory or explicitly --resume its checkpoint')
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    train_transform, val_transform = BCDTransforms.get_transform_pipelines(args)
    train_data = sorted_dataset(args.file_root, 'train', train_transform, args.train_limit)
    val_data = sorted_dataset(args.file_root, 'val', val_transform, args.val_limit)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(torch_version=torch.__version__, cuda_version=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(), train_pairs=len(train_data), val_pairs=len(val_data),
                  upstream_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parents[1], text=True).strip(),
                  protocol='train gradients; val checkpoint selection; test only with --final-test',
                  note='Batch size, step budget and any subset differ from paper; no exact replication claim.')
    write_json(args.output / ('resume_config.json' if args.resume else 'config.json'), config)
    model = Trainer(args).to(args.device).float()
    print(f'Parameters: {sum(x.numel() for x in model.parameters())}; GPU: {config["gpu"]}', flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(.9, .99), eps=1e-8, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    if args.profile_only:
        measurements = []
        for size in args.profile_batches:
            try:
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                pre, post, target = batch(train_data, np.arange(size) % len(train_data), args.device)
                frames_before = model.encoder.perception_frames.detach().clone()
                torch.cuda.synchronize()
                start = time.perf_counter()
                for _ in range(3):
                    optimizer.zero_grad(set_to_none=True)
                    with torch.cuda.amp.autocast(enabled=args.amp):
                        output = model.update_bcd(pre, post)
                    loss = BCEDiceLoss(output.float(), target)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                torch.cuda.synchronize()
                row = {'batch_size': size, 'seconds_per_step_including_warmup': (time.perf_counter() - start) / 3,
                       'peak_allocated_MiB': torch.cuda.max_memory_allocated() / 2**20,
                       'peak_reserved_MiB': torch.cuda.max_memory_reserved() / 2**20,
                       'loss': loss.item(), 'finite_loss': bool(torch.isfinite(loss).item()),
                       'all_active_gradients_finite': all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None),
                       'active_parameter_count': sum(p.numel() for p in model.parameters() if p.grad is not None),
                       'perception_frames_max_update': (model.encoder.perception_frames.detach() - frames_before).abs().max().item(),
                       'note': 'Sequential batches in one process; allocator reservation can carry over.'}
                if not row['finite_loss'] or not row['all_active_gradients_finite'] or row['perception_frames_max_update'] == 0:
                    raise FloatingPointError('Loss, gradients or perception-frame updates failed verification')
                del output, loss, pre, post, target, frames_before
            except torch.cuda.OutOfMemoryError as exc:
                row = {'batch_size': size, 'out_of_memory': True,
                       'memory_fraction_limit': args.memory_fraction,
                       'peak_allocated_MiB': torch.cuda.max_memory_allocated() / 2**20,
                       'error': str(exc)}
                measurements.append(row)
                print(json.dumps(row), flush=True)
                break
            measurements.append(row)
            print(json.dumps(row), flush=True)
        write_json(args.output / 'profile.json', measurements)
        return

    generator = torch.Generator().manual_seed(args.seed)
    order, cursor, start_step, best = [], 0, 0, -1.
    if args.resume:
        ckpt = torch.load(args.resume, map_location='cpu')
        for key in ('steps', 'batch_size', 'lr', 'seed', 'amp', 'train_limit', 'val_limit', 'train_pairs', 'val_pairs', 'file_root', 'output'):
            if ckpt['config'].get(key) != config.get(key):
                raise ValueError(f'Resume config mismatch for {key}: {ckpt["config"].get(key)!r} != {config.get(key)!r}')
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scaler.load_state_dict(ckpt['scaler'])
        start_step, best = ckpt['step'], ckpt['best_val_f1']
        order, cursor = ckpt['order'], ckpt['cursor']
        generator.set_state(ckpt['generator'])
        random.setstate(ckpt['python_rng'])
        np.random.set_state(ckpt['numpy_rng'])
        torch.set_rng_state(ckpt['torch_rng'])
        torch.cuda.set_rng_state_all(ckpt['cuda_rng'])
    torch.cuda.reset_peak_memory_stats()
    wall = time.perf_counter()
    losses = []
    history = args.output / 'history.jsonl'
    for step in range(start_step + 1, args.steps + 1):
        model.train()
        if cursor >= len(order):
            order = torch.randperm(len(train_data), generator=generator).tolist()
            cursor = 0
        ids = order[cursor:cursor + args.batch_size]
        cursor += len(ids)
        pre, post, target = batch(train_data, ids, args.device)
        lr = args.lr * (1 - (step - 1) / args.steps) ** .9
        if step <= 200:
            lr = args.lr * (.1 + .9 * step / 200)
        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=args.amp):
            pred = model.update_bcd(pre, post)
        loss = BCEDiceLoss(pred.float(), target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Non-finite loss at step {step}')
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.item())
        if step == 1 or step % args.log_every == 0:
            torch.cuda.synchronize()
            record = {'step': step, 'train_loss': float(np.mean(losses)), 'lr': lr,
                      'elapsed_seconds': time.perf_counter() - wall,
                      'peak_allocated_MiB': torch.cuda.max_memory_allocated() / 2**20,
                      'peak_reserved_MiB': torch.cuda.max_memory_reserved() / 2**20}
            print(json.dumps(record), flush=True)
            with history.open('a', encoding='utf-8') as f:
                f.write(json.dumps(record) + '\n')
            losses.clear()
        if step % args.eval_every == 0 or step == args.steps:
            val = evaluate(model, val_data, args, step, 'val')
            with history.open('a', encoding='utf-8') as f:
                f.write(json.dumps(val) + '\n')
            if val['F1'] > best:
                best = val['F1']
                torch.save(model.state_dict(), args.output / 'best_model.pth')
                write_json(args.output / 'best_validation.json', val)
            state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                         step=step, best_val_f1=best, order=order, cursor=cursor, generator=generator.get_state(),
                         python_rng=random.getstate(), numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all(), config=config)
            torch.save(state, args.output / 'latest.tmp')
            (args.output / 'latest.tmp').replace(args.output / 'latest.pth')
    summary = {'status': 'completed', 'step': args.steps, 'best_validation_F1': best,
               'run_seconds': time.perf_counter() - wall, 'test_evaluated': False,
               'peak_allocated_MiB': torch.cuda.max_memory_allocated() / 2**20,
               'peak_reserved_MiB': torch.cuda.max_memory_reserved() / 2**20,
               'config': config}
    if args.final_test:
        test_data = sorted_dataset(args.file_root, 'test', val_transform, 0)
        model.load_state_dict(torch.load(args.output / 'best_model.pth', map_location=args.device))
        summary['test'] = evaluate(model, test_data, args, args.steps, 'test')
        summary['test_evaluated'] = True
    write_json(args.output / 'result.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
