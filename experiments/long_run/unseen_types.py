"""Evaluate unilateral haze, directional blur and photometric shifts on validation tiles."""
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import torch.nn.functional as F

from analysis_validation import RUNS, g, load_model, save, scenes_for, setup

VIEWS = [side + "_" + name for name in ("haze", "motion_blur", "photometric") for side in ("old", "new")]


def transform(x, name, ids):
    if name == "haze":
        return .6*x + .4
    if name == "photometric":
        unit = ((x + 1) / 2 - .5) * .7 + .6
        return (unit * x.new_tensor([1.10, 1., .90])[None, :, None, None]).clamp(0, 1)*2-1
    # Nine equally weighted samples along a line. Bilinear splatting avoids angle-dependent mass.
    kernels = np.zeros((len(ids), 9, 9), dtype=np.float32)
    for row, tile_id in enumerate(ids):
        angle = np.random.default_rng(int(tile_id)).uniform(0, np.pi)
        for t in range(-4, 5):
            x0, y0 = 4 + t*np.cos(angle), 4 + t*np.sin(angle)
            for u in {int(np.floor(x0)), int(np.ceil(x0))}:
                for v in {int(np.floor(y0)), int(np.ceil(y0))}:
                    kernels[row, v, u] += (1-abs(u-x0))*(1-abs(v-y0))/9
    weight = torch.as_tensor(kernels, device=x.device).repeat_interleave(3, dim=0)[:, None]
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect").flatten(0, 1)[None]
    return F.conv2d(padded, weight, groups=3*len(ids)).reshape_as(x)


@torch.inference_mode()
def run_counts(run, cfg, data, ids, args):
    cache = RUNS/run/"unseen_counts_step20000.npz"
    checkpoint = (RUNS/run/"step_20000.pth").stat()
    names = np.array([data.file_list[i] for i in ids])
    identity = dict(tiles=names, views=np.array(VIEWS), stamp=checkpoint.st_mtime_ns,
                    size=checkpoint.st_size, protocol=1)
    if cache.exists() and not args.limit:
        with np.load(cache) as src:
            if all(k in src and np.array_equal(src[k], val) for k, val in identity.items()):
                return src["counts"]
        raise ValueError(f"Cache identity mismatch: {cache}")
    model = load_model(run, cfg)
    counts = np.zeros((len(ids), len(VIEWS), 4), dtype=np.int64)
    for start in range(0, len(ids), args.batch_size):
        indices = ids[start:start+args.batch_size]
        a, b, truth = g.batch(data, indices, "cuda")
        truth = truth.long().reshape(len(indices), -1)*2
        for col, view in enumerate(VIEWS):
            side, name = view.split("_", 1)
            p, q = (transform(a,name,indices), b) if side=="old" else (a, transform(b,name,indices))
            result = truth + (model.update_bcd(p,q)>.5).reshape(len(indices),-1)
            for j, row in enumerate(result.cpu().numpy()):
                counts[start+j,col] = np.bincount(row, minlength=4)
    if not args.limit:
        with NamedTemporaryFile(dir=cache.parent, suffix=".npz", delete=False) as f:
            np.savez_compressed(f, counts=counts, **identity)
        g.Path(f.name).replace(cache)
    return counts


def main():
    args, configs, cfg, data, ids = setup("unseen_types")
    counts = {}
    for run in configs:
        print(f"Evaluating {run} on {len(ids)} validation tiles",flush=True)
        counts[run] = run_counts(run,cfg,data,ids,args)
    result = g.summarize(counts,configs,scenes_for(data,ids),20000,views=VIEWS)
    save(g.HERE/(args.out+".json"), result)


if __name__ == "__main__":
    main()
