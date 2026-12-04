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

**Class and rules.** One class `vehicle` = car, bus, truck. Motorcycles are not labelled (almost
none in the clips; D has some — see below). Parked vehicles are labelled. A vehicle is labelled if
≥ ~30 % of it is visible. Same rules for train and eval.

**Frames.** All clips at 10 fps for labelling (so neighbouring frames can be linked); training uses
every 5th frame, eval uses all 10 fps frames (306 + 179 = 485 frames).

**Auto-labelling — two models** (`scripts/label_frames.py`):
`yolo11x` (COCO, car/bus/truck) and YOLO-World `yolov8x-worldv2` (prompts "car", "truck", "bus").
Each runs on 640×640 tiles with 20 % overlap (far cars are 5–14 px and vanish if the frame is
downscaled) **plus** on the whole frame at 1280 (the provided eval clip has ~400 px cars that tiles cut
in half). Tile boxes → NMS (IoU 0.5) → `drop_contained` (a box ≥ 80 % inside a larger one is a piece of
a car). Confidence 0.15: on a test frame real moving cars scored only 0.37–0.49.

**Merging** (`merge_labels.py`): boxes matched between the two labellers (greedy, IoU ≥ 0.3) are
accepted, unmatched boxes from either side are kept and become suspects. Agreement: A 49 %, B 57 %,
C 81 %, D 36 %, eval 26 %, eval_far 59 %.

**Review per object, not per box** (`review_tracks.py`, `apply_review.py`). Boxes are linked across
frames into tracks (centre distance ≤ 1.5 × box diagonal — IoU fails for fast cars — gaps ≤ 3 frames
allowed). A track where the labellers agree on < 50 % of its frames is suspicious; each one is shown
once as a crop on a contact sheet. I marked tracks that are not vehicles (`bad.txt`: whole track
removed) and real vehicles with a wrong box (`fix.txt`: box removed only where another box already
covers the car). One decision fixes a static false positive on hundreds of frames.

| clip | model boxes | suspicious tracks | removed: not a vehicle | bad box (dup removed / kept) | reviewed |
|---|---|---|---|---|---|
| A | 4111 | 162 | 15 tracks, 128 boxes | — | all |
| B | 4049 | 394 | 222 tracks, 730 boxes | — | all |
| C | 4599 | 69 | 55 tracks, 248 boxes | — | all |
| D | 7995 | 842 | 52 tracks, 1476 boxes | — | sheets 1–2 of 18 (longest tracks) |
| eval | 890 | 36 | 13 tracks, 37 boxes | — | all |
| eval_far | 17864 | 1232 | 37 tracks, 86 boxes | 16 tracks: 27 / 34 | all |

**Rule 2 totals:** ~39.5 k model boxes, **2705 removed** as not-a-vehicle, **27 removed** as duplicate
bad boxes, **34 imprecise boxes kept**, **0 added by hand** (missed vehicles were recovered only by the
second labeller and the full-frame pass). Typical false positives: rooftop units, road barriers, litter,
street lamps, signs, slivers next to cars, motorcycles. **Known gaps:** D is only partly reviewed
(remaining labels may contain motorcycles); I checked for false boxes, not for missed vehicles — in the
dense jam of eval_far both labellers miss cars (visible in `outputs/eval_frames/eval_far_0120.jpg`).

## Training

**Model** (`configs/yolo11_p34_tiny.yaml`): YOLO11n cut down from 2.6 M to **466,982 parameters**
(464,868 after layer fusion, 3.1 GFLOPs at 640). Narrowing alone was not enough (width 0.125 still
810 k: most parameters sit in the P5/32 level), so I **removed the P5/32 level and the C2PSA attention
block**, detect on **P3/8 and P4/16** only, width 0.1875, one class. P5 is of little use for 5–90 px
vehicles anyway.

**Data** (`build_dataset.py`): 640×640 tiles at native resolution from every 5th frame of A–D
(boxes clipped to the tile, kept if ≥ 50 % inside; 1 in 5 empty tiles kept). **Validation = last 20 %
of each train clip, with a 2 s gap** so near-identical neighbouring frames don't leak. ~1.8 k train
tiles, 536 val tiles (1383 vehicles).

**Training:** Ultralytics, from scratch, 100 epochs (25 min on an RTX 4050), batch 16,
augmentations: mosaic, `scale=0.9` (eval has cars much larger than any in train), vertical +
horizontal flips (top-down views have no "up"). Checkpoint = best val fitness. Val: P 0.71, R 0.59,
mAP50 0.65, mAP50-95 0.42. mAP was still rising at epoch 100.

## Eval setup

* Eval = provided clip (Pexels 32179597) + added clip 2818521, 485 frames at 10 fps (0.81 min).
  Labels: the same pipeline + review as train (see Labels).
* Inference (`detect.py`): tiles 640 + whole frame at 640, NMS, then threshold + `drop_contained`.
  1.7 ms per 640 tile on the RTX 4050; a 4K frame is 32 tiles + 1 → ~60 ms per frame on that GPU.
* **Rule 1:** the confidence threshold (**0.35**) is the best F1 on the train-val split
  (`evaluate.py` prints the scan); checkpoint and epochs also come from train-val only.
  The eval clips were only labelled, reviewed and measured.
* Matching: a detection is correct at IoU ≥ 0.3 (for 8–16 px boxes a 2 px shift already costs ~0.5 IoU);
  mAP uses IoU 0.5. TP / FN take the band of the ground-truth box, FP the band of the predicted box;
  objects beyond 400 m are ignored. False alarms / min uses the formula from the task, FP × 60 / N_frames.
* Time to first detection: ground-truth boxes are linked into tracks with the same tracker; for each
  vehicle, time from its first labelled frame to the first frame it is detected.

## Results

| Metric | 0–200 m | 200–400 m |
|---|---|---|
| Detection rate TP / (TP + FN) | 0.81 | 0.30 |
| Precision TP / (TP + FP) | 0.80 | 0.59 |
| False alarms / min (FP × 60 / N_frames) | 364.6 | 110.4 |
| Time to first detection, s (mean) | 0.05 | 0.16 |
| mAP@0.5 (bonus) | 0.78 | 0.32 |
| Ground-truth boxes | 14240 | 4275 |
| Vehicles detected / never detected | 1271 / 188 | 462 / 567 |

Frames: `outputs/eval_frames/` (green = ground truth, red = detector). Videos:
`outputs/detector_eval.mp4`, `outputs/detector_eval_far.mp4`. Full numbers: `outputs/metrics.json`.

**Reading the numbers.**
* The detector is solid up close and **weak at 200–400 m**: those cars are 8–16 px, about one P3 cell.
  Most "never detected" far vehicles are exactly these.
* **False alarms / min is high because eval_far is a dense highway** (~37 vehicles per frame) and part
  of the "false" alarms are real cars missing from the labels (dense jam, see above), plus duplicate
  boxes on long trucks. The number is an upper bound.
* **Time to first detection is not reliable on eval_far:** in dense traffic the ground-truth tracks
  break into pieces, and a piece "appears" while the car is already being detected (median 0.0 s).
  On the provided eval clip, where tracks are clean, the mean is 0.06 s (0–200 m only; that clip has
  no far vehicles).

## What next

* **Far vehicles:** a P2/4 detection head (4 px cells), more far vehicles in train (A/B-like clips),
  longer training (mAP still rising) — then compare 200–400 m detection rate.
* **Labels:** review the rest of D, and look for *missed* vehicles, not only false ones (e.g. a third
  labeller or a higher-resolution pass on dense traffic).
* **False alarms per event, not per frame:** count a false track once instead of every frame.
* **Speed on the board:** 32 tiles per 4K frame is expensive; try fewer tiles where the horizon is
  (near cars don't need tiles) and measure on the actual hardware.
* **Distance:** the 70° HFOV and 1.8 m car width are assumptions; with real camera intrinsics the bands
  would be exact.

**Decided not to do:** hand-annotating from scratch (rule 2); motorcycles as a class (too few);
re-labelling train clips with the full-frame pass (train cars are ≤ ~90 px, tiles see them fully).

## Rules checklist

| # | Rule | How it is handled |
|---|---|---|
| 1 | Eval clip out of every decision | Threshold, checkpoint and epochs chosen on the train-val split (last 20 % of train clips + 2 s gap) |
| 2 | Labels come from a model, then corrected | Two auto-labellers; per-track review: 2705 boxes removed, 27 duplicates removed, 34 imprecise kept, 0 added |
| 3 | No ready-made aerial datasets | Only COCO-pretrained yolo11x / YOLO-World for labelling; the detector is trained from scratch on our tiles |
| 4 | Both distance bands have data | Provided eval clip is all < 50 m → added Pexels 2818521 (~65–400 m), see Data |
| 5 | Detector < 500k parameters | 466,982 (no P5, P3+P4 heads, width 0.1875), see Training |
| 6 | README ≤ 4 pages, logs separate | Logs and side experiments: `notes/experiments.md` |

## AI usage

I used Claude (Anthropic) throughout: as a reviewer and tutor for the plan, the distance formula and
my code, and as a coder under a deadline. **Written by me** (with hints and code review): the box
utilities in `scripts/boxes.py` (`iou`, YOLO read/write, `tile_starts`, `nms`, `match`), the tiling
loop in `label_frames.py`, `merge_labels.py`. **Written by Claude** and reviewed by me: `track`,
`center_match`, `drop_contained`, `review_tracks.py`, `apply_review.py`, the model config,
`build_dataset.py`, `detect.py`, `evaluate.py`, `render_outputs.py`, `measure_distance.py`.
**My decisions and manual work:** choosing and measuring the extra eval clip, labelling rules,
reviewing all contact sheets, choosing the review strategy. README drafted with Claude, edited by me.
