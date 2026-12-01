"""Check paired input shifts and the gradients from perception-feature supervision on CPU."""
import argparse
import ctypes
import gc
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
if os.name == "nt":
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000):
        raise ctypes.WinError(ctypes.get_last_error())
else:
    os.nice(8)

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
SEED = 20261123
MARGIN = 16
WEIGHT = 0.1
LR = 2e-4


def read_png(path, mode):
    with Image.open(path) as image:
        return np.array(image.convert(mode))


def image_tensor(arr):
    return torch.from_numpy(arr).permute(2, 0, 1)[None].float().div(255).sub(.5).div(.5)


def digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def choose_tiles(train):
    names = sorted(p.name for p in (train / "label").glob("*.png"))
    random.Random(SEED).shuffle(names)
    positives, empty = [], []
    for name in names:
        gt = read_png(train / "label" / name, "L") > 0
        if gt[MARGIN:-MARGIN, MARGIN:-MARGIN].any() and len(positives) < 2:
            positives.append(name)
        elif not gt.any() and not empty:
            empty.append(name)
        if len(positives) == 2 and empty:
            return positives + empty
    raise ValueError("Training split did not supply two positive and one all-zero tile")


def reflect_shift(tensor, dx, dy):
    h, w = tensor.shape[-2:]
    m = max(abs(dx), abs(dy))
    padded = F.pad(tensor, (m, m, m, m), mode="reflect")
    return padded[:, :, m-dy:m-dy+h, m-dx:m-dx+w]


def prepare(train, name, dx, dy):
    pre = read_png(train / "t1" / name, "RGB")
    post = read_png(train / "t2" / name, "RGB")
    gt = read_png(train / "label" / name, "L") > 0
    h, w = gt.shape
    assert pre.shape == post.shape == (256, 256, 3) and gt.shape == (256, 256)
    a, b = image_tensor(pre), image_tensor(post)
    fixed_label = torch.from_numpy(gt.copy())[None, None].float()
    shifted = reflect_shift(b, dx, dy)

    # Independent integer-coordinate reflection oracle, including the outermost pixels.
    yy = np.arange(h) - dy
    xx = np.arange(w) - dx
    yy = (h - 1) - np.abs(np.mod(yy, 2*(h-1)) - (h-1))
    xx = (w - 1) - np.abs(np.mod(xx, 2*(w-1)) - (w-1))
    expected = post[yy[:, None], xx[None, :]]
    assert torch.equal(image_tensor(expected), shifted)
    assert np.array_equal(expected[MARGIN:-MARGIN, MARGIN:-MARGIN],
                          post[MARGIN-dy:h-MARGIN-dy, MARGIN-dx:w-MARGIN-dx])
    y = fixed_label[:, :, MARGIN:-MARGIN, MARGIN:-MARGIN]
    assert np.array_equal(y[0, 0].numpy(), gt[MARGIN:-MARGIN, MARGIN:-MARGIN])
    info = dict(tile=name, dx=dx, dy=dy, changed_pixels_full=int(gt.sum()),
                changed_pixels_scored=int(y.sum()), t1_sha256=digest(pre),
                t2_sha256=digest(post), moved_t2_sha256=digest(expected), label_mask_sha256=digest(gt),
                reflection_verified=True, scored_area_uses_real_pixels=True,
                one_reference_t1_and_label_for_both_views=True)
    return (a, b, shifted, y), (pre, post, expected, gt), info


def write_panel(pictures, infos, path):
    tile_size, gap, title, header, footer = 240, 8, 34, 27, 8
    columns = ("前期原图 T1", "后期原图 T2", "仅平移的 T2", "固定标注叠加在 T1")
    fontpath = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc"
    if fontpath.exists():
        font = ImageFont.truetype(str(fontpath), 15)
    else:
        columns = ("Original T1", "Original T2", "Shifted T2", "Fixed label on T1")
        font = ImageFont.load_default()
    width = gap + len(columns) * (tile_size + gap)
    height = header + len(infos) * (title + tile_size + footer)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    for i, txt in enumerate(columns):
        draw.text((gap + i*(tile_size+gap), 3), txt, fill="black", font=font)
    for i, ((pre, post, moved, gt), info) in enumerate(zip(pictures, infos)):
        y = header + i*(title+tile_size+footer)
        draw.text((gap, y), f"{info['tile']}   dx={info['dx']:+d}, dy={info['dy']:+d} px",
                  font=font, fill="#223c35")
        eroded = Image.fromarray(gt).convert("L").filter(ImageFilter.MinFilter(3))
        edge = gt & ~np.asarray(eroded).astype(bool)
        overlay = pre.copy()
        overlay[gt] = (overlay[gt].astype(float)*.47 + np.array([240, 80, 47])*.53).astype(np.uint8)
        overlay[edge] = [252, 184, 64]
        for j, arr in enumerate((pre, post, moved, overlay)):
            pic = Image.fromarray(arr)
            ImageDraw.Draw(pic).rectangle((MARGIN, MARGIN, 255-MARGIN, 255-MARGIN), outline="#50e5c1")
            pic = pic.resize((tile_size, tile_size), Image.Resampling.LANCZOS)
            canvas.paste(pic, (gap+j*(tile_size+gap), y+title))
    canvas.save(path)

def forward(model, t1, t2):
    # Same BCD inference entry point used by the official trainer, capture its encoder output.
    features = []
    def capture(_module, _inputs, output):
        features.append(output[1][0])
    hook = model.encoder.register_forward_hook(capture)
    try:
        mask = model.update_bcd(t1, t2)
    finally:
        hook.remove()
    assert len(features) == 1 and mask.shape == (1,1,256,256)
    return mask[:, :, MARGIN:-MARGIN, MARGIN:-MARGIN], features[0]


def consistency(clean, shifted):
    h, w = shifted.shape[-2:]
    assert clean.shape == shifted.shape and h*MARGIN % 256 == 0 and w*MARGIN % 256 == 0
    cy, cx = h*MARGIN//256, w*MARGIN//256
    orig = clean.detach()[:, :, cy:-cy, cx:-cx]
    moved = shifted[:, :, cy:-cy, cx:-cx]
    a = F.normalize(orig, dim=1, eps=1e-8)
    b = F.normalize(moved, dim=1, eps=1e-8)
    # Half the squared L2 distance between unit channel-vectors equals 1 - cosine
    # for nonzero vectors, and is exactly zero when both vectors are zero.
    return .5 * (a-b).square().sum(dim=1).mean()


def run_arm(arm, config, data, loss_fn, trainer):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    args = SimpleNamespace(dataset="LEVIR-CD", num_perception_frame=1, num_class=1,
                           in_height=256, in_width=256, device="cpu", pretrained=config["backbone"])
    model = trainer(args).cpu().float()
    model.load_state_dict(torch.load(config["checkpoint"], map_location="cpu"), strict=True)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, betas=(.9, .99), eps=1e-8, weight_decay=1e-4)
    probe = model.encoder.fc[1][0].weight
    reference = probe.detach().clone()
    first = {}
    steps = []
    for ix, (a, original, moved, y) in enumerate(data):
        # Reset per step so B/C see identical stochastic masks for their respective forwards.
        torch.manual_seed(SEED + ix + 1)
        optimizer.zero_grad(set_to_none=True)
        start = time.monotonic()
        clean_mask, clean_feat = forward(model, a, original)
        target_feat = clean_feat.detach()
        clean_loss = .5 * loss_fn(clean_mask, y)
        clean_value = clean_loss.detach().item()*2
        clean_loss.backward()
        del clean_loss, clean_feat, clean_mask

        shifted_mask, shifted_feat = forward(model, a, moved)
        shifted_task = .5 * loss_fn(shifted_mask, y)
        con = consistency(target_feat, shifted_feat)
        if arm == "C" and ix == 0:
            first["expected_extra_gradient"] = torch.autograd.grad(WEIGHT*con, probe, retain_graph=True)[0].detach().clone()
        objective = shifted_task + WEIGHT*con if arm == "C" else shifted_task
        assert torch.isfinite(objective + clean_value) and torch.isfinite(con)
        objective.backward()
        if ix == 0:
            first["probe_gradient"] = probe.grad.detach().clone()
            first["initial"] = reference
        optimizer.step()
        if ix == 0:
            first["updated"] = probe.detach().clone()
        steps.append(dict(clean_supervised=clean_value, shifted_supervised=shifted_task.item()*2,
                          feature_consistency=con.item(), total=clean_value*.5+objective.item(),
                          stage_feature_shape=list(shifted_feat.shape),
                          elapsed_s=round(time.monotonic()-start, 3)))
        del con, objective, shifted_feat, shifted_mask, shifted_task, target_feat
    first["final"] = probe.detach().clone()
    assert all(torch.isfinite(v).all() for v in model.parameters())
    print(f"{arm}: {len(steps)} steps finished", flush=True)
    return steps, first


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE/"run")
    parser.add_argument("--protocol", type=Path, default=HERE.parent/"full_shift"/"protocol.json")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = json.loads(args.protocol.read_text(encoding="utf-8"))
    actual_sha = hashlib.sha256(Path(cfg["checkpoint"]).read_bytes()).hexdigest()
    assert cfg["checkpoint_sha256"] == actual_sha
    sys.path.insert(0, cfg["repo"])
    from model.trainer import Trainer
    from model.utils import BCEDiceLoss

    train = Path(cfg["dataset"])/"train"
    names = choose_tiles(train)
    offsets = ((4,0),(0,-2),(-1,0))
    bundles = [prepare(train, n, *shift) for n, shift in zip(names, offsets)]
    data, pictures, infos = zip(*bundles)
    write_panel(pictures, infos, args.out/"data-check.png")
    b_rows, b = run_arm("B", cfg, data, BCEDiceLoss, Trainer)
    gc.collect()
    c_rows, c = run_arm("C", cfg, data, BCEDiceLoss, Trainer)
    assert torch.equal(b["initial"], c["initial"])
    for key in ("clean_supervised", "shifted_supervised", "feature_consistency"):
        assert abs(b_rows[0][key]-c_rows[0][key]) < 1e-7
    extra = c["expected_extra_gradient"]
    delta = c["probe_gradient"]-b["probe_gradient"]
    err = (delta-extra).norm().item()
    change = (c["updated"]-b["updated"]).norm().item()
    checks = dict(identical_initial_probe=True, equal_initial_view_losses=True,
                  base_gradient_norm=b["probe_gradient"].norm().item(),
                  extra_regularizer_gradient_norm=extra.norm().item(),
                  observed_gradient_difference_norm=delta.norm().item(), gradient_identity_residual_norm=err,
                  step1_parameter_difference_norm=change,
                  step3_parameter_difference_norm=(b["final"]-c["final"]).norm().item(),
                  step1_elements_different=int(torch.count_nonzero(b["updated"]-c["updated"])))
    max_weight_difference = max(change, checks["step3_parameter_difference_norm"])
    checks["passed"] = bool(extra.norm().item()>1e-9 and delta.norm().item()>1e-9
                            and err<=max(1e-7, extra.norm().item()*2e-4) and max_weight_difference>1e-9)
    report = dict(seed=SEED, device="cpu", threads=1, split="train", checkpoint_sha256=actual_sha,
                  stage_index_zero_based=1, margin_px=MARGIN, consistency_weight=WEIGHT, learning_rate=LR,
                  steps_per_arm=len(names), probe="encoder.fc.1.0.weight", shared_optimizer="Adam, fresh state for both arms",
                  supervision="mean of clean and shifted reference-grid BCE+Dice on common inner crop",
                  consistency="mean half squared channel-normalized distance; clean target detached",
                  bn="train mode in both arms, separate clean then shifted forwards in fixed order",
                  tiles=infos, B=b_rows, C=c_rows, checks=checks)
    (args.out/"smoke.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),encoding="utf8")
    if not checks["passed"]:
        raise RuntimeError(f"One or more gradient/update checks failed: {checks}")
    print("Verified B/C gradients and updates", flush=True)


if __name__ == "__main__":
    main()
