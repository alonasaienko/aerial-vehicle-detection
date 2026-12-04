import random
import shutil
from pathlib import Path

import cv2

from boxes import read_yolo, square, tile_starts, xyxy_to_yolo

CLIPS = ["A", "B", "C", "D"]
STEP = 5          # кожен 5-й кадр
VAL_FRAC = 0.2
GAP = 20          # кадрів (2 с при 10 к/с)
TILE = 640
MIN_VISIBLE = 0.5
KEEP_EMPTY = 0.2

random.seed(0)
out = Path("data/dataset")
if out.exists():
    shutil.rmtree(out)
for split in ("train", "val"):
    (out / "images" / split).mkdir(parents=True)
    (out / "labels" / split).mkdir(parents=True)

stats = {s: dict(frames=0, tiles=0, boxes=0) for s in ("train", "val")}
for clip in CLIPS:
    labels_dir = Path("data/labels/clean") / clip
    assert labels_dir.exists(), f"{labels_dir}: спершу python3 scripts/apply_review.py {clip}"
    frame_paths = sorted((Path("data/frames") / clip).glob("*.jpg"))
    n = len(frame_paths)
    val_start = int(n * (1 - VAL_FRAC))
    for t, img_path in enumerate(frame_paths):
        if t % STEP:
            continue
        if t < val_start - GAP:
            split = "train"
        elif t >= val_start:
            split = "val"
        else:
            continue  
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        boxes = read_yolo(labels_dir / (img_path.stem + ".txt"), w, h)
        stats[split]["frames"] += 1
        for y0 in tile_starts(h, TILE):
            for x0 in tile_starts(w, TILE):
                tile_boxes = []
                for x1, y1, x2, y2, conf in boxes:
                    cx1, cy1 = max(x1, x0) - x0, max(y1, y0) - y0
                    cx2, cy2 = min(x2, x0 + TILE) - x0, min(y2, y0 + TILE) - y0
                    if cx2 > cx1 and cy2 > cy1 and \
                            (cx2 - cx1) * (cy2 - cy1) >= MIN_VISIBLE * square((x1, y1, x2, y2)):
                        tile_boxes.append((cx1, cy1, cx2, cy2, conf))
                if not tile_boxes and random.random() > KEEP_EMPTY:
                    continue
                tile = img[y0:y0 + TILE, x0:x0 + TILE]
                th, tw = tile.shape[:2]
                name = f"{clip}_{img_path.stem}_{x0}_{y0}"
                cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), tile)
                lines = ["0 %.6f %.6f %.6f %.6f" % xyxy_to_yolo(*b[:4], tw, th) for b in tile_boxes]
                (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
                stats[split]["tiles"] += 1
                stats[split]["boxes"] += len(tile_boxes)

(out / "data.yaml").write_text(
    f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: vehicle\n")
for split, s in stats.items():
    print(f"{split}: {s['frames']} frames -> {s['tiles']} tiles, {s['boxes']} boxes")
