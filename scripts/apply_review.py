import json
import sys
from pathlib import Path

import cv2

from boxes import read_yolo, write_yolo

clip = sys.argv[1]
frames_dir = Path("data/frames") / clip
merged_dir = Path("data/labels/merged") / clip
review_dir = Path("data/review") / clip
clean_dir = Path("data/labels/clean") / clip
clean_dir.mkdir(parents=True, exist_ok=True)

track_ids = json.loads((review_dir / "track_ids.json").read_text())
bad = set()
for line in (review_dir / "bad.txt").read_text().splitlines():
    line = line.split("#")[0].replace(",", " ")
    bad.update(int(v) for v in line.split())

frame_paths = sorted(frames_dir.glob("*.jpg"))
img_h, img_w = cv2.imread(str(frame_paths[0])).shape[:2]

n_before = n_after = 0
for img_path in frame_paths:
    boxes = read_yolo(merged_dir / (img_path.stem + ".txt"), img_w, img_h)
    ids = track_ids[img_path.stem]
    assert len(ids) == len(boxes), f"{img_path.name}: розмітка й треки не збігаються, перезапусти review_tracks.py"
    kept = [box for box, tid in zip(boxes, ids) if tid not in bad]
    write_yolo(clean_dir / (img_path.stem + ".txt"), kept, img_w, img_h)
    n_before += len(boxes)
    n_after += len(kept)

print(f"{clip}: {len(bad)} bad tracks, removed {n_before - n_after} of {n_before} boxes, kept {n_after}")
