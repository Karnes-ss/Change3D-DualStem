"""Evaluate an image-only alignment decision on the positive validation pairs."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def translate(image, dx, dy):
    margin = max(abs(dx), abs(dy))
    if margin == 0:
        return image
    h, w = image.shape[-2:]
    pad = F.pad(image, (margin,)*4, mode="reflect")
    y, x = margin - dy, margin - dx
    return pad[:, :, y:y+h, x:x+w]


def read_tensor(path):
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB")).copy()
    return torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(255.).sub(.5).div(.5)


def main():
    folder = Path(sys.argv[1])
    config = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    sys.path.insert(0, config["repo"])
    from model.trainer import Trainer
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = Trainer(SimpleNamespace(dataset="LEVIR-CD",num_perception_frame=1,num_class=1,
        in_height=256,in_width=256,device="cpu",pretrained=config["pretrained"])).cpu().eval()
    model.load_state_dict(torch.load(config["checkpoint"], map_location="cpu"), strict=True)
    raw = {(r["tile"],r["shift"]):r for r in csv.DictReader((folder/"positive.csv").open())}
    regs = list(csv.DictReader((folder/"registration.csv").open(encoding="utf-8-sig")))
    data = Path(config["dataset"])/"val"
    with torch.inference_mode(), (folder/"corrected.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tile","shift","correction_x","correction_y","tn","fp","fn","tp"])
        for r in regs:
            tile, k = r["tile"], r["shift"]
            if k not in ("0","4"):
                continue
            orig = raw[tile,k]
            assert (orig["dx_unit"],orig["dy_unit"]) == (r["dx_unit"],r["dy_unit"])
            cx, cy = int(r["correction_x"]), int(r["correction_y"])
            if cx == 0 and cy == 0:
                counts = [int(orig[v]) for v in ("tn","fp","fn","tp")]
            else:
                a = read_tensor(data/"t1"/tile)
                b = read_tensor(data/"t2"/tile)
                shifted = translate(b, int(r["injected_x"]), int(r["injected_y"]))
                aligned = translate(shifted, cx, cy)
                pred = model.update_bcd(a, aligned)[0,0,16:-16,16:-16].numpy()>.5
                with Image.open(data/"label"/tile) as im:
                    gt = np.asarray(im.convert("L"))[16:-16,16:-16] > 0
                counts = np.bincount((gt*2+pred).ravel(),minlength=4)
                np.savez_compressed(folder/"positive_masks"/f"{tile}.{k}.aligned.npz",mask=np.packbits(pred))
            writer.writerow([tile,k,cx,cy,*counts])


if __name__ == "__main__":
    main()
