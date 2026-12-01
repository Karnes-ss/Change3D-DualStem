"""Measure changes that straddle the original Change3D tile grid on validation scenes."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent


def main():
    cv2.setNumThreads(1)
    protocol = json.loads((HERE.parent / "full_shift" / "protocol.json").read_text(encoding="utf8"))
    directory = Path(protocol["dataset"]) / "val" / "label"
    groups = {}
    for path in directory.glob("*.png"):
        scene, row, col = path.stem.rsplit("_", 2)
        groups.setdefault(scene, []).append((int(row[1:]), int(col[1:]), path))
    count = crossing = small = pixels = small_pixels = scenes_with_crossing = 0
    for tiles in groups.values():
        assert len({(r,c) for r,c,p in tiles}) == 16
        mask = np.zeros((1024, 1024), np.uint8)
        for r, c, path in tiles:
            with Image.open(path) as image:
                mask[r*256:r*256+256, c*256:c*256+256] = np.asarray(image.convert("L")) > 0
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        scene_crossing = 0
        for x, y, w, h, area in stats[1:]:
            if x == 0 or y == 0 or x+w == 1024 or y+h == 1024 or area < 16:
                continue
            count += 1
            pixels += int(area)
            scene_crossing += int(x//256 != (x+w-1)//256 or y//256 != (y+h-1)//256)
            if area <= 512:
                small += 1
                small_pixels += int(area)
        crossing += scene_crossing
        scenes_with_crossing += int(scene_crossing > 0)
    out = {"split": "val", "scenes": len(groups), "connectivity": 8,
           "policy": "positive label values, original 1024x1024 scenes; omit components smaller than 16 pixels or touching outer scene border",
           "components": count, "cross_tile_boundaries": crossing, "scenes_with_crossings": scenes_with_crossing,
           "changed_pixels_in_components": pixels, "components_16_to_512_px": small,
           "changed_pixels_in_16_to_512_px_components": small_pixels}
    (HERE / "label_profile.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
