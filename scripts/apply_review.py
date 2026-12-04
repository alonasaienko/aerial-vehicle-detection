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

def read_ids(path):
    if not path.exists():
        return set()
    ids = set()
    for line in path.read_text().splitlines():
        ids.update(int(v) for v in line.split("#")[0].replace(",", " ").split())
    return ids


def overlaps(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


track_ids = json.loads((review_dir / "track_ids.json").read_text())
bad = read_ids(review_dir / "bad.txt")  
fix = read_ids(review_dir / "fix.txt") 

frame_paths = sorted(frames_dir.glob("*.jpg"))
img_h, img_w = cv2.imread(str(frame_paths[0])).shape[:2]

n_before = n_after = n_bad = n_dup = n_imperfect = 0
for img_path in frame_paths:
    boxes = read_yolo(merged_dir / (img_path.stem + ".txt"), img_w, img_h)
    ids = track_ids[img_path.stem]
    assert len(ids) == len(boxes), f"{img_path.name}: розмітка й треки не збігаються, перезапусти review_tracks.py"
    kept = []
    for k, (box, tid) in enumerate(zip(boxes, ids)):
        if tid in bad:
            n_bad += 1
        elif tid in fix and any(overlaps(box, o) for m, o in enumerate(boxes) if m != k):
            n_dup += 1
        else:
            n_imperfect += tid in fix
            kept.append(box)
    write_yolo(clean_dir / (img_path.stem + ".txt"), kept, img_w, img_h)
    n_before += len(boxes)
    n_after += len(kept)

print(f"{clip}: {len(bad)} bad tracks ({n_bad} boxes removed), {len(fix)} bad-box tracks "
      f"({n_dup} duplicate boxes removed, {n_imperfect} kept as the only box on the car); "
      f"{n_before} -> {n_after} boxes")
