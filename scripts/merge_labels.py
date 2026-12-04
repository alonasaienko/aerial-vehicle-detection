import sys
from pathlib import Path
import cv2
import csv

from boxes import read_yolo, match, write_yolo, drop_contained

clip = sys.argv[1]

frames_dir = Path("data/frames") / clip
a_dir = Path("data/labels/yolo11x") / clip
b_dir = Path("data/labels/yolo_world") / clip
merged_dir = Path("data/labels/merged") / clip
merged_dir.mkdir(parents=True, exist_ok=True)

first = sorted(frames_dir.glob("*.jpg"))[0]
img_h, img_w = cv2.imread(str(first)).shape[:2]

n_pairs = n_only_a = n_only_b = 0

review_f = open(merged_dir / "review.csv", "w", newline="")
writer = csv.writer(review_f)
writer.writerow(["frame", "source", "x1", "y1", "x2", "y2", "conf"])

for img_path in sorted(frames_dir.glob("*.jpg")):
    name = img_path.stem                           
    boxes_a = read_yolo(a_dir / (name + ".txt"), img_w, img_h)
    boxes_b = read_yolo(b_dir / (name + ".txt"), img_w, img_h)

    pairs, only_a, only_b = match(boxes_a, boxes_b)

    merged = drop_contained([a for a, b in pairs] + only_a + only_b)
    write_yolo(merged_dir / (name + ".txt"), merged, img_w, img_h)

    n_pairs += len(pairs)
    n_only_a += len(only_a)
    n_only_b += len(only_b)

    for x1, y1, x2, y2, conf in only_a:
        writer.writerow([img_path.name, "only_yolo11x", round(x1), round(y1), round(x2), round(y2), round(conf, 2)])

    for x1, y1, x2, y2, conf in only_b:
        writer.writerow([img_path.name, "only_world", round(x1), round(y1), round(x2), round(y2), round(conf, 2)])

review_f.close()

total = n_pairs + n_only_a + n_only_b
print(f"{clip}: pairs {n_pairs}, only_yolo11x {n_only_a}, only_world {n_only_b}, "
      f"agreement {n_pairs / total:.1%}")