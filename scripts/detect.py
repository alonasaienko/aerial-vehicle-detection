import sys
from pathlib import Path

import cv2
import torch
from torchvision.ops import nms
from ultralytics import YOLO

from boxes import tile_starts, write_yolo

TILE = 640
CONF = 0.05

frames_dir, out_dir, weights = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
out_dir.mkdir(parents=True, exist_ok=True)
model = YOLO(weights)

for img_path in sorted(frames_dir.glob("*.jpg")):
    frame = cv2.imread(str(img_path))
    h, w = frame.shape[:2]
    origins = [(x0, y0) for y0 in tile_starts(h, TILE) for x0 in tile_starts(w, TILE)]
    tiles = [frame[y0:y0 + TILE, x0:x0 + TILE] for x0, y0 in origins]
    boxes = []
    for (x0, y0), res in zip(origins, model(tiles, imgsz=TILE, conf=CONF, verbose=False)):
        for (x1, y1, x2, y2), conf in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist()):
            boxes.append((x1 + x0, y1 + y0, x2 + x0, y2 + y0, conf))
    res = model(frame, imgsz=TILE, conf=CONF, verbose=False)[0]
    for (x1, y1, x2, y2), conf in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist()):
        boxes.append((x1, y1, x2, y2, conf))
    if boxes:
        t = torch.tensor(boxes)
        boxes = [boxes[i] for i in nms(t[:, :4], t[:, 4], 0.5).tolist()]
    write_yolo(out_dir / (img_path.stem + ".txt"), boxes, w, h)
print(f"{frames_dir}: done -> {out_dir}")
