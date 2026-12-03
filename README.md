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
