import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from boxes import drop_contained, read_yolo, track

HFOV = 70
W_CAR = 1.8
IOU_THR = 0.3        
FPS = 10            
VAL_FRAC = 0.2
TRAIN_CLIPS = ["A", "B", "C", "D"]
EVAL_CLIPS = ["eval", "eval_far"]
BANDS = {"0–200 m": (0, 200), "200–400 m": (200, 400)}


def load_clip(clip, only_val=False):
    frame_paths = sorted((Path("data/frames") / clip).glob("*.jpg"))
    if only_val:
        frame_paths = frame_paths[int(len(frame_paths) * (1 - VAL_FRAC)):]
    h, w = cv2.imread(str(frame_paths[0])).shape[:2]
    f = (max(w, h) / 2) / math.tan(math.radians(HFOV / 2))
    frames = []
    for p in frame_paths:
        gt = read_yolo(Path("data/labels/clean") / clip / (p.stem + ".txt"), w, h)
        preds = read_yolo(Path("data/preds") / clip / (p.stem + ".txt"), w, h)
        frames.append((gt, preds))
    return frames, f


def band_of(box, f):
    d = W_CAR * f / max(box[2] - box[0], 1e-6)
    for name, (lo, hi) in BANDS.items():
        if lo <= d < hi:
            return name
    return None


def iou_matrix(a, b):
    a, b = np.asarray(a, float)[:, :4], np.asarray(b, float)[:, :4]
    w = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = w * h
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def greedy_match(gt, preds, thr):
    if not gt or not preds:
        return []
    m = iou_matrix(gt, preds)
    used, pairs = set(), []
    for j in sorted(range(len(preds)), key=lambda j: -preds[j][4]):
        best, best_iou = None, thr
        for i in range(len(gt)):
            if i not in used and m[i, j] >= best_iou:
                best, best_iou = i, m[i, j]
        if best is not None:
            used.add(best)
            pairs.append((best, j))
    return pairs


def post(preds, thr):
    return drop_contained([p for p in preds if p[4] >= thr])

val = [(gt, preds) for clip in TRAIN_CLIPS for gt, preds in load_clip(clip, only_val=True)[0]]
scan = []
for thr in np.arange(0.05, 0.91, 0.05):
    tp = fp = fn = 0
    for gt, preds in val:
        p = post(preds, thr)
        k = len(greedy_match(gt, p, IOU_THR))
        tp, fp, fn = tp + k, fp + len(p) - k, fn + len(gt) - k
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    scan.append((round(float(thr), 2), tp / max(tp + fp, 1), tp / max(tp + fn, 1), f1))
THR = max(scan, key=lambda r: r[3])[0]
print("threshold scan on train-val (thr, precision, recall, F1):")
for r in scan:
    print(f"  {r[0]:.2f}  P {r[1]:.3f}  R {r[2]:.3f}  F1 {r[3]:.3f}" + ("  <- chosen" if r[0] == THR else ""))

tp, fp, fn = defaultdict(int), defaultdict(int), defaultdict(int)
ttfd, never = defaultdict(list), defaultdict(int)
ttfd_clip = defaultdict(list)  # (clip, band) -> секунди
ap_records, n_gt = defaultdict(list), defaultdict(int)
n_frames = 0
for clip in EVAL_CLIPS:
    frames, f = load_clip(clip)
    n_frames += len(frames)
    gt_ids = track([gt for gt, _ in frames])
    first_seen, first_hit = {}, {}
    for t, ((gt, preds), ids) in enumerate(zip(frames, gt_ids)):
        p = post(preds, THR)
        pairs = greedy_match(gt, p, IOU_THR)
        hit_gt = {i for i, _ in pairs}
        hit_pred = {j for _, j in pairs}
        for i, box in enumerate(gt):
            b = band_of(box, f)
            first_seen.setdefault(ids[i], (t, b))
            if b is None:
                continue
            if i in hit_gt:
                tp[b] += 1
            else:
                fn[b] += 1
        for i in hit_gt:
            first_hit.setdefault(ids[i], t)
        for j, box in enumerate(p):
            b = band_of(box, f)
            if j not in hit_pred and b is not None:
                fp[b] += 1
        all_pairs = dict((j, i) for i, j in greedy_match(gt, preds, 0.5))
        for box in gt:
            if band_of(box, f):
                n_gt[band_of(box, f)] += 1
        for j, box in enumerate(preds):
            b = band_of(gt[all_pairs[j]], f) if j in all_pairs else band_of(box, f)
            if b is not None:
                ap_records[b].append((box[4], j in all_pairs))
    for tid, (t0, b) in first_seen.items():
        if b is None:
            continue
        if tid in first_hit:
            ttfd[b].append((first_hit[tid] - t0) / FPS)
            ttfd_clip[(clip, b)].append((first_hit[tid] - t0) / FPS)
        else:
            never[b] += 1


def average_precision(records, npos):
    if npos == 0:
        return float("nan")
    records = sorted(records, key=lambda r: -r[0])
    hits = np.array([r[1] for r in records], float)
    tp_c, fp_c = np.cumsum(hits), np.cumsum(1 - hits)
    recall = tp_c / npos
    precision = tp_c / np.maximum(tp_c + fp_c, 1e-9)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    recall = np.concatenate([[0], recall])
    return float(np.sum((recall[1:] - recall[:-1]) * precision))


minutes = n_frames / FPS / 60
result = {"threshold": THR, "iou_thr": IOU_THR, "eval_frames": n_frames, "eval_minutes": round(minutes, 2),
          "bands": {}}
for b in BANDS:
    result["bands"][b] = {
        "gt_boxes": tp[b] + fn[b],
        "detection_rate": tp[b] / max(tp[b] + fn[b], 1),
        "precision": tp[b] / max(tp[b] + fp[b], 1),
        "false_alarms_per_min": fp[b] * 60 / n_frames,          # формула із завдання: FP × 60 / N_frames
        "fp_per_minute_of_video": fp[b] / minutes,               # якщо рахувати кожен кадр при 10 к/с
        "time_to_first_detection_s_mean": float(np.mean(ttfd[b])) if ttfd[b] else None,
        "time_to_first_detection_s_median": float(np.median(ttfd[b])) if ttfd[b] else None,
        "time_to_first_detection_s_mean_per_clip": {
            c: (float(np.mean(ttfd_clip[(c, b)])) if ttfd_clip[(c, b)] else None) for c in EVAL_CLIPS},
        "vehicles_detected": len(ttfd[b]),
        "vehicles_never_detected": never[b],
        "mAP50": average_precision(ap_records[b], n_gt[b]),
    }

rows = [("Detection rate TP / (TP + FN)", "detection_rate", "{:.2f}"),
        ("Precision TP / (TP + FP)", "precision", "{:.2f}"),
        ("False alarms / min (FP × 60 / N_frames)", "false_alarms_per_min", "{:.1f}"),
        ("Time to first detection, s (mean)", "time_to_first_detection_s_mean", "{:.2f}"),
        ("Time to first detection, s (median)", "time_to_first_detection_s_median", "{:.2f}"),
        ("mAP@0.5", "mAP50", "{:.2f}")]
md = ["| Metric | " + " | ".join(BANDS) + " |", "|---|" + "---|" * len(BANDS)]
for title, key, fmt in rows:
    cells = [fmt.format(result["bands"][b][key]) if result["bands"][b][key] is not None else "—" for b in BANDS]
    md.append(f"| {title} | " + " | ".join(cells) + " |")
for c in EVAL_CLIPS:
    md.append(f"| Time to first detection, s (mean), {c} only | " + " | ".join(
        "—" if result["bands"][b]["time_to_first_detection_s_mean_per_clip"][c] is None
        else f"{result['bands'][b]['time_to_first_detection_s_mean_per_clip'][c]:.2f}" for b in BANDS) + " |")
md.append(f"| FP per minute of video (every frame at {FPS} fps) | " + " | ".join(
    f"{result['bands'][b]['fp_per_minute_of_video']:.0f}" for b in BANDS) + " |")
md.append(f"| GT boxes | " + " | ".join(str(result["bands"][b]["gt_boxes"]) for b in BANDS) + " |")
md.append(f"| Vehicles detected / never detected | " + " | ".join(
    f"{result['bands'][b]['vehicles_detected']} / {result['bands'][b]['vehicles_never_detected']}" for b in BANDS) + " |")
md_text = "\n".join(md) + (f"\n\nConfidence threshold {THR} (chosen on train-val by F1), detection = IoU ≥ {IOU_THR}, "
                           f"{n_frames} eval frames at {FPS} fps = {minutes:.2f} min.\n")
Path("outputs").mkdir(exist_ok=True)
Path("outputs/metrics.md").write_text(md_text)
Path("outputs/metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
print()
print(md_text)
