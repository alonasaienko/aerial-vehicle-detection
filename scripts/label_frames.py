from ultralytics import YOLO
import cv2
import sys
from pathlib import Path

from boxes import tile_starts, nms, drop_contained, xyxy_to_yolo
frames_dir = sys.argv[1]
out = sys.argv[2]
model_name = sys.argv[3]
out_dir = Path(out)
out_dir.mkdir(parents=True, exist_ok=True)

model = YOLO(model_name)
classes = None if "world" in model_name else [2, 5, 7]
if "world" in model_name:
    model.set_classes(["car", "truck", "bus"])

for img_path in sorted(Path(frames_dir).glob("*.jpg")):
    frame = cv2.imread(str(img_path))
    h, w = frame.shape[:2]
    all_boxes = []

    for y0 in tile_starts(h):
        for x0 in tile_starts(w):
            tile = frame[y0:y0+640, x0:x0+640]
            res = model(tile, conf=0.15, classes=classes, verbose=False)[0]
            for (x1, y1, x2, y2), conf in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist()):
                all_boxes.append((x1 + x0, y1 + y0, x2 + x0, y2 + y0, conf))
    res = model(frame, imgsz=1280, conf=0.15, classes=classes, verbose=False)[0]
    for (x1, y1, x2, y2), conf in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist()):
        all_boxes.append((x1, y1, x2, y2, conf))
    kept = drop_contained(nms(all_boxes))
    lines = []

    for x1, y1, x2, y2, conf in kept:
        cx, cy, bw, bh = xyxy_to_yolo(x1, y1, x2, y2, w, h)
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {conf:.4f}")
    (out_dir / (img_path.stem + ".txt")).write_text("\n".join(lines))
    print(img_path.name, len(kept))