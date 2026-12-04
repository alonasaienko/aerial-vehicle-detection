import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2

from boxes import drop_contained, match, read_yolo, track

CROP = 160          
COLS, ROWS = 8, 6   

clip = sys.argv[1]
frames_dir = Path("data/frames") / clip
a_dir = Path("data/labels/yolo11x") / clip
b_dir = Path("data/labels/yolo_world") / clip
out_dir = Path("data/review") / clip
out_dir.mkdir(parents=True, exist_ok=True)

frame_paths = sorted(frames_dir.glob("*.jpg"))
img_h, img_w = cv2.imread(str(frame_paths[0])).shape[:2]

frames = []
for img_path in frame_paths:
    a = read_yolo(a_dir / (img_path.stem + ".txt"), img_w, img_h)
    b = read_yolo(b_dir / (img_path.stem + ".txt"), img_w, img_h)
    pairs, only_a, only_b = match(a, b)
    frames.append(drop_contained([(*pa, "both") for pa, pb in pairs]
                                 + [(*x, "yolo11x") for x in only_a]
                                 + [(*x, "world") for x in only_b]))

ids = track(frames)
(out_dir / "track_ids.json").write_text(
    json.dumps({p.stem: frame_ids for p, frame_ids in zip(frame_paths, ids)}))

members = defaultdict(list)  # id -> [(номер кадру, бокс)]
for t, (boxes, frame_ids) in enumerate(zip(frames, ids)):
    for box, tid in zip(boxes, frame_ids):
        members[tid].append((t, box))

rows = []
for tid, items in members.items():
    sources = [box[5] for _, box in items]
    rows.append(dict(
        id=tid, n_frames=len(items), first=frame_paths[items[0][0]].name,
        last=frame_paths[items[-1][0]].name,
        share_both=round(sources.count("both") / len(items), 2),
        only_yolo11x=sources.count("yolo11x"), only_world=sources.count("world"),
        mean_conf=round(sum(box[4] for _, box in items) / len(items), 2),
    ))
suspicious = sorted((r for r in rows if r["share_both"] < 0.5), key=lambda r: -r["n_frames"])

with open(out_dir / "tracks.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]) + ["suspicious"])
    writer.writeheader()
    for r in sorted(rows, key=lambda r: r["id"]):
        writer.writerow({**r, "suspicious": r["share_both"] < 0.5})

cells = []
for r in suspicious:
    t, (x1, y1, x2, y2, *_) = members[r["id"]][len(members[r["id"]]) // 2]
    img = cv2.imread(str(frame_paths[t]))
    side = int(max(96, 4 * max(x2 - x1, y2 - y1)))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    cx0 = int(min(max(cx - side / 2, 0), max(img_w - side, 0)))
    cy0 = int(min(max(cy - side / 2, 0), max(img_h - side, 0)))
    crop = img[cy0:cy0 + side, cx0:cx0 + side].copy()
    cv2.rectangle(crop, (int(x1 - cx0), int(y1 - cy0)), (int(x2 - cx0), int(y2 - cy0)),
                  (0, 255, 0), max(1, side // 160))
    crop = cv2.resize(crop, (CROP, CROP))
    src = "Y" if r["only_yolo11x"] >= r["only_world"] else "W"
    label = f"{r['id']} n{r['n_frames']} {src}"
    cv2.rectangle(crop, (0, 0), (CROP, 18), (0, 0, 0), -1)
    cv2.putText(crop, label, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cells.append(crop)

per_sheet = COLS * ROWS
for k in range(0, len(cells), per_sheet):
    page = cells[k:k + per_sheet]
    page += [page[0] * 0] * (per_sheet - len(page))
    grid = cv2.vconcat([cv2.hconcat(page[r * COLS:(r + 1) * COLS]) for r in range(ROWS)])
    cv2.imwrite(str(out_dir / f"sheet_{k // per_sheet + 1:03d}.jpg"), grid)

bad = out_dir / "bad.txt"
if not bad.exists():
    bad.write_text("# ID хибних треків через пробіл або з нового рядка\n")

print(f"{clip}: {len(rows)} tracks, {len(suspicious)} suspicious "
      f"({sum(r['n_frames'] for r in suspicious)} boxes), "
      f"{(len(cells) + per_sheet - 1) // per_sheet} sheets")
