# Aerial vehicle detection (<500k params)

## Data

| Role | Pexels ID | Resolution | Length | Distance range (measured) |
|---|---|---|---|---|
| train A | 8968356 | 1920×1080 | 19 s | ~375–480 m |
| train B | 5382494 | 3840×2160 | 31 s | ~150–640 m |
| train C | 8457857 | 3840×2160 | 17 s | ~60–270 m |
| train D | 3405804 | 3840×2160 | 25 s | ~55–185 m |
| eval | 32179597 | 2160×3840 | 31 s | ~30–50 m |
| eval (added) | 2818521 | 2560×1440 | 18 s | ~65 m → ~400 m (camera tilts up) |

**Added eval clip (rule 4).** The provided eval clip is shot top-down at low altitude:
every vehicle is within ~50 m, so the 200–400 m band would be empty. I added Pexels 2818521,
where the camera tilts from near-nadir to an oblique view; vehicles on frame 16 measure
~240–390 m. Two other candidates were rejected (one almost entirely beyond 400 m,
one mostly under 300 m). 2818521 is only available in 2560×1440 on Pexels.

**Distance estimate.** d ≈ W · f_px / w_px, f_px = (image width / 2) / tan(HFOV / 2).
Assumptions: passenger car width W = 1.8 m (width, not length: in oblique views the length
is foreshortened); HFOV = 70° (typical drone camera, the real value is unknown).
Limitations: trucks and buses are wider, so their distance is underestimated;
at 5–10 px a 1-pixel error is 10–20 % of the distance; a different HFOV shifts all
distances (60° → +21 %, 84° → −22 %).

**Imbalance.** Train clips do contain vehicles at 200–400 m (A, B, partly C), but most
training vehicles are closer than 200 m. Far vehicles are only 5–14 px wide on the full
frame, so the detector is trained on native-resolution tiles rather than downscaled frames.

## Labels

**Class.** One class, `vehicle` = car, bus, truck. Motorcycles are not labelled: there are
almost none in the clips, too few for the detector to learn them. A motorcycle detected
on the eval clips therefore counts as a false positive (negligible in practice).

**Labelling rules.** Parked vehicles are labelled (from a drone they are targets too).
A vehicle is labelled if at least ~30 % of it is visible (cut by the frame edge or hidden
under a bridge). The same rules apply to train and eval.

**Frames.** All clips are sampled at 10 fps for labelling, so that temporal checks
(flicker, one-frame boxes) work between neighbouring frames. Training uses every 5th
frame (2 fps); eval uses all 10 fps frames.

**Auto-labelling.** `scripts/label_frames.py` runs a COCO-pretrained `yolo11x`
(classes car / bus / truck → `vehicle`) on 640×640 tiles with 20 % overlap, shifts the
boxes back to frame coordinates and merges tiles with NMS (IoU 0.5). Tiling is needed
because far vehicles are only 5–14 px wide on the full frame and would disappear if the
frame were downscaled to the model input. The confidence threshold is deliberately low
(0.15): on a test frame of clip B, real moving cars scored only 0.37–0.49, so a usual 0.5
threshold would have dropped them. False positives are cheaper to remove during review
than misses are to find.

**Second labeller (planned).** YOLO-World (open-vocabulary, prompts "car", "truck", "bus")
on the same tiles. Boxes found by only one of the two labellers go to the review list.

**Review (planned).** Suspicious boxes are collected automatically and reviewed first:
disagreement between labellers, flicker, one-frame boxes, duplicates, low confidence,
size outliers. Counts of added / removed / fixed boxes: TBD.

## Training

## Eval setup

## Results

| Metric | 0–200 m | 200–400 m |
|---|---|---|
| Detection rate TP / (TP + FN) | | |
| Precision TP / (TP + FP) | | |
| False alarms / min | | |
| Time to first detection, s | | |
| mAP@0.5 (bonus) | | |

## What next

## Rules checklist

| # | Rule | How it is handled |
|---|---|---|
| 1 | Eval clip out of every decision | |
| 2 | Labels come from a model, then corrected | |
| 3 | No ready-made aerial datasets | |
| 4 | Both distance bands have data | Provided eval clip is all < 50 m → added Pexels 2818521 (~65–400 m), see Data |
| 5 | Detector < 500k parameters | |
| 6 | README ≤ 4 pages, logs separate | |

## AI usage

I used Claude (Anthropic) as a reviewer and tutor: discussing the plan, checking the
distance formula and assumptions, reviewing my code and explaining mistakes.
The box utilities in `scripts/boxes.py` (`iou`, `read_yolo`, `tile_starts`, `nms`) and
the tiling loop in `scripts/label_frames.py` I wrote myself with hints; the measurement tool `scripts/measure_distance.py` were written by Claude.
