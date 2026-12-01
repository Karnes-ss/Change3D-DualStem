"""Evaluate a final B, C or D checkpoint on matched clean and shifted LEVIR-CD validation tiles."""
import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
FULL = HERE.parent / "full_shift"
RUN = HERE / "run"
CONFUSION = ("tn", "fp", "fn", "tp")
FIELDS = ("scene", "tile", "changed", "dx", "dy", "shift", *CONFUSION)
MARGIN = 16
PIXELS = (256-2*MARGIN)**2
EXAMPLES = {
    "val_25_r3_c2.png": "原检查点对错位较敏感的图块",
    "val_52_r2_c0.png": "原检查点检测相对稳定的图块",
    "val_40_r1_c3.png": "整块无变化标注的图块",
}


def mask_path(arm_path, tile, shift):
    return arm_path / "examples" / f"{Path(tile).stem}_{shift}px.png"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def plan_from_counts(path):
    """Read the exact per-tile geometry and target counts used in the initial stress test."""
    plan = defaultdict(dict)
    keys = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            scene, tile, shift = row["scene"], row["tile"], int(row["shift"])
            info = (int(row["changed"]), int(row["dx"]), int(row["dy"]), int(row["tp"])+int(row["fn"]))
            if ((tile, shift) in keys or shift not in (0, 4) or scene != tile.rsplit("_",2)[0] or
                    info[0] not in (0, 1) or abs(info[1])+abs(info[2]) != 1 or
                    (tile in plan[scene] and plan[scene][tile] != info)):
                raise ValueError(f"Inconsistent prior geometry or label at {tile}, offset {shift}")
            keys.add((tile, shift))
            plan[scene][tile] = info
    if len(keys) != 2048 or len(plan) != 64:
        raise ValueError("Expected 1,024 paired tiles from 64 original validation scenes")
    for scene, group in plan.items():
        directions = Counter(info[1:3] for info in group.values())
        if len(group) != 16 or len(directions) != 4 or set(directions.values()) != {4}:
            raise ValueError(f"Unbalanced or incomplete geometry for {scene}")
    return dict(plan)


def validation_rows(path, scene_plan):
    expected = {(s, tile, offset) for s, group in scene_plan.items() for tile in group for offset in (0, 4)}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            scene, tile, shift = row["scene"], row["tile"], int(row["shift"])
            key = (scene, tile, shift)
            if key not in expected:
                raise ValueError(f"Unexpected or repeated row in {path}: {key}")
            expected.remove(key)
            counts = tuple(int(row[c]) for c in CONFUSION)
            flags = tuple(int(row[c]) for c in ("changed", "dx", "dy"))
            if (min(counts)<0 or sum(counts)!=PIXELS or
                    flags+(counts[2]+counts[3],) != scene_plan[scene][tile]):
                raise ValueError(f"Target or counts changed in {path}: {key}")
            yield row
    if expected:
        raise ValueError(f"Incomplete validation results in {path}; missing {len(expected)} rows")


def atomic_csv(path, rows):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, result):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("B","C","D"), required=True)
    parser.add_argument("--device", choices=("cuda","cpu"), default="cpu")
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--protocol", type=Path, default=FULL / "protocol.json")
    parser.add_argument("--prior-counts", type=Path, default=FULL / "counts.csv")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--dataset", type=Path, help="LEVIR-CD root containing val/")
    parser.add_argument("--backbone", type=Path)
    args = parser.parse_args()
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    data = Path(args.dataset or protocol["dataset"])/"val"
    repo = Path(args.repo or protocol["repo"])
    backbone = Path(args.backbone or protocol["backbone"])
    arm_path = args.run / args.arm
    checkpoint = args.checkpoint or arm_path / "final.pth"
    plan = plan_from_counts(args.prior_counts)
    names = {n for g in plan.values() for n in g}
    for folder in ("t1", "t2", "label"):
        if {p.name for p in (data/folder).glob("*.png")} != names:
            raise ValueError(f"{folder} filename set differs from paired validation plan")
    manifest = dict(arm=args.arm, weight_sha256=sha256(checkpoint), origin_sha256=protocol["checkpoint_sha256"],
                    protocol_sha256=sha256(args.protocol), geometry_sha256=sha256(args.prior_counts),
                    architecture_sha256=sha256(repo/"model"/"trainer.py"), device=args.device,
                    torch_version=str(torch.__version__), threshold=.5, margin=MARGIN, offsets=[0,4],
                    normalization="(RGB/255 - 0.5)/0.5", pad="reflect", split="val", version=1)
    val_dir = arm_path/"val_scenes"
    val_dir.mkdir(parents=True, exist_ok=True)
    (arm_path/"examples").mkdir(exist_ok=True)
    record = arm_path/"eval_protocol.json"
    if record.exists():
        if json.loads(record.read_text(encoding="utf8")) != manifest:
            raise ValueError(f"Existing evaluation in {arm_path} has different weights or settings; use a fresh run.")
    elif any(val_dir.glob("*.csv")):
        raise ValueError("Found scene results with no matching evaluation protocol")
    else:
        write_json(record, manifest)
    sys.path.insert(0, str(repo))
    from model.trainer import Trainer
    config = SimpleNamespace(dataset="LEVIR-CD",num_perception_frame=1,num_class=1,
                             in_height=256,in_width=256,device=args.device,pretrained=str(backbone))
    model = Trainer(config).cpu().float()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
    model = model.to(args.device).eval()

    def rgb(path):
        with Image.open(path) as im:
            arr = np.array(im.convert("RGB"))
        if arr.shape != (256,256,3):
            raise ValueError(f"Unexpected input size: {path}")
        return torch.from_numpy(arr).permute(2,0,1)[None].to(device=args.device, dtype=torch.float32).div_(255.).sub_(.5).div_(.5)

    def example_is_ready(tile, shift):
        try:
            with Image.open(mask_path(arm_path,tile,shift)) as image:
                if image.mode != "L" or image.size != (224,224):
                    return False
                image.verify()
            return True
        except (FileNotFoundError, OSError, SyntaxError):
            return False

    scenes = sorted(plan, key=lambda s:int(s.rsplit("_",1)[1]))
    yield_path = os.environ.get("BC_YIELD_FILE")
    with torch.inference_mode():
        for index, scene in enumerate(scenes, start=1):
            if yield_path and Path(yield_path).exists():
                print("Yield requested; saved validation scenes retained.", flush=True)
                sys.exit(75)
            path = val_dir / (scene+".csv")
            if path.exists():
                list(validation_rows(path, {scene: plan[scene]}))
                if all(example_is_ready(tile,k) for tile in plan[scene] if tile in EXAMPLES for k in (0,4)):
                    continue
            results = []
            for tile, (changed,dx,dy,gt_count) in sorted(plan[scene].items()):
                a, b = rgb(data/"t1"/tile), rgb(data/"t2"/tile)
                with Image.open(data/"label"/tile) as im:
                    label = np.array(im.convert("L"))>0
                gt = label[MARGIN:-MARGIN,MARGIN:-MARGIN]
                if label.shape!=(256,256) or int(label.any())!=changed or int(gt.sum())!=gt_count:
                    raise ValueError(f"Ground truth disagrees with prior validation at {tile}")
                pad = F.pad(b,(4,4,4,4),mode="reflect")
                for shift in (0,4):
                    x,y=4-shift*dx,4-shift*dy
                    prob=model.update_bcd(a,pad[:,:,y:y+256,x:x+256])[0,0,MARGIN:-MARGIN,MARGIN:-MARGIN]
                    pred=(prob>.5).cpu().numpy()
                    cm=np.bincount((gt*2+pred).ravel(),minlength=4)
                    results.append(dict(scene=scene,tile=tile,changed=changed,dx=dx,dy=dy,shift=shift,**dict(zip(CONFUSION,cm))))
                    if tile in EXAMPLES:
                        final=mask_path(arm_path,tile,shift)
                        temp=final.with_name(f".{final.name}.{os.getpid()}.tmp")
                        Image.fromarray(pred.astype(np.uint8)*255).save(temp,format="PNG")
                        temp.replace(final)
            atomic_csv(path, results)
            if yield_path and Path(yield_path).exists():
                print(f"Yield requested after writing {scene}.", flush=True)
                sys.exit(75)
            if index%4==0 or index==1:
                print(f"{args.arm} validation {index}/64 scenes ({index*16}/1024 tiles)", flush=True)
    def gather():
        for scene in scenes:
            yield from validation_rows(val_dir/(scene+".csv"), {scene:plan[scene]})
    output=arm_path/"validation.csv"
    atomic_csv(output, gather())
    print(f"{args.arm} validation complete: {output}", flush=True)

if __name__ == "__main__":
    main()
