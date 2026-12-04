import json
import os
import subprocess
import tempfile
from pathlib import Path

import cv2

from boxes import drop_contained, read_yolo

FRAMES = {"eval": ["0050", "0150", "0250"], "eval_far": ["0030", "0120", "0170"]}
VIDEO_WIDTH = 960
THR = json.loads(Path("outputs/metrics.json").read_text())["threshold"]
out_frames = Path("outputs/eval_frames")
out_frames.mkdir(parents=True, exist_ok=True)


def draw(clip, img_path, with_gt):
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    lw = max(2, w // 1000)
    if with_gt:
        for x1, y1, x2, y2, _ in read_yolo(Path("data/labels/clean") / clip / (img_path.stem + ".txt"), w, h):
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), lw)
    preds = read_yolo(Path("data/preds") / clip / (img_path.stem + ".txt"), w, h)
    for x1, y1, x2, y2, conf in drop_contained([p for p in preds if p[4] >= THR]):
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), lw)
        cv2.putText(img, f"{conf:.2f}", (int(x1), int(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4 * lw, (0, 0, 255), max(1, lw // 2))
    legend = "green: ground truth   red: detector" if with_gt else f"detector, conf >= {THR}"
    cv2.rectangle(img, (0, 0), (w, 18 * lw), (0, 0, 0), -1)
    cv2.putText(img, f"{clip} {img_path.stem}   {legend}", (8, 14 * lw), cv2.FONT_HERSHEY_SIMPLEX,
                0.5 * lw, (255, 255, 255), max(1, lw // 2))
    return img


for clip, stems in FRAMES.items():
    for stem in stems:
        img = draw(clip, Path("data/frames") / clip / f"{stem}.jpg", with_gt=True)
        cv2.imwrite(str(out_frames / f"{clip}_{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])

for clip in FRAMES:
    with tempfile.TemporaryDirectory() as tmp:
        for k, img_path in enumerate(sorted((Path("data/frames") / clip).glob("*.jpg"))):
            img = draw(clip, img_path, with_gt=False)
            h, w = img.shape[:2]
            scale = VIDEO_WIDTH / w
            img = cv2.resize(img, (VIDEO_WIDTH, int(h * scale) // 2 * 2))
            cv2.imwrite(f"{tmp}/{k:05d}.jpg", img)
        subprocess.run(["/usr/bin/ffmpeg", "-y", "-loglevel", "error", "-framerate", "10", "-i", f"{tmp}/%05d.jpg",
                        "-c:v", "libx264", "-crf", "26", "-pix_fmt", "yuv420p",
                        f"outputs/detector_{clip}.mp4"], check=True,
                       env={k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"})
print("frames:", sorted(p.name for p in out_frames.glob("*.jpg")))
print("videos:", sorted(p.name for p in Path("outputs").glob("*.mp4")))
