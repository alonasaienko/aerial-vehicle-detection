# Experiment log

| date | what | result | decision |
|---|---|---|---|
| 2026-12-03 | Distance check of the provided eval clip (Pexels 32179597, file 13722965), 15 frames at 0.5 fps | Low-altitude top-down shot; all vehicles ~30–50 m | 200–400 m band is empty → rule 4 → look for an extra eval clip |
| 2026-12-03 | Candidate: Pexels clip with horizon, 9 s | Vehicles ~350 m and beyond | Rejected: almost everything > 400 m |
| 2026-12-03 | Candidate: Pexels clip, overcast, 27 s | ~70–300 m | Backup only: few vehicles at 300–400 m |
| 2026-12-03 | Candidate: Pexels 2818521 (camera tilts from near-nadir to oblique), frame 16, 8 passenger cars | 237–390 m | Added as second eval clip (eval_far) |
| 2026-12-03 | Resolution of 2818521 | 2560×1440 although the file is named uhd_3840_2160; re-downloading gives the same | Keep 1440p (no 4K on Pexels) |
| 2026-12-03 | Distance range in train clips (frames at 0.5 fps, farthest cars measured) | A 375–478 m (1080p, cars 5–7 px); B 147–638 m; C 62–273 m; D 56–186 m (nadir, camera rising) | 200–400 m present in train (A, B, partly C); most vehicles < 200 m → imbalance |
| 2026-12-03 | Size of far vehicles | 5–14 px wide on the full frame | Downscaling to 640 input would shrink them to ~2 px → train on native-resolution tiles; tiling or larger input at inference |

Distance method: `scripts/measure_distance.py`, d = 1.8 m · f_px / width_px, f_px = (image width / 2) / tan(35°) (HFOV 70° assumed).
Measurement error: ±1 px click error ≈ ±10–20 % at 5–10 px.

## Labelling

| date | what | result | decision |
|---|---|---|---|
| 2026-12-03 | yolo11x (COCO, car/bus/truck), 640 tiles, overlap 0.2, NMS 0.5, conf 0.15 — test frame B/0050 | 7 boxes; real moving cars only 0.37–0.49 conf | Keep conf 0.15 for labelling: a 0.5 threshold would drop real cars |
| 2026-12-03 | yolo11x on all clips at 10 fps | 1404 frames labelled | — |
| 2026-12-03 | YOLO-World (yolov8x-worldv2, prompts car/truck/bus), same tiling — clip B | 6149 boxes vs 3479 for yolo11x (19.6 vs 11.1 per frame) | Check visually |
| 2026-12-03 | Visual comparison, frame B/0050 (yolo11x red, World green) | Both: 2 moving + 2 parked cars, far car, rooftop object (both wrong). Only World: +1 far car (0.33), 3 false positives (flower bed / tree shadow, pole, bush; conf 0.33–0.37). Only yolo11x: parked car (0.27) | Neither labeller is enough alone → merge both and review the disagreements. Raising World's threshold would also drop its far car (0.33) |
| 2026-12-04 | `match` (greedy, IoU ≥ 0.3), frame B/0050 | 6 pairs / 1 only yolo11x / 4 only World | Matches the visual check |
| 2026-12-04 | `match` over all frames of B | 2665 pairs / 814 only yolo11x / 3484 only World, agreement 38.3 % | ~4300 disagreeing boxes — too many to review one by one. Static false positives repeat on every frame → link boxes across frames into objects and review per object |
| 2026-12-04 | Re-run YOLO-World with `set_classes(["car","truck","bus"])` (first run on B had no class prompts → generic vocabulary) | B: only-World boxes 3484 → 902, agreement 38 % → 57 % | Use prompted run for all clips |
| 2026-12-04 | Agreement yolo11x vs World, all clips | A 49 %, B 57 %, C 81 %, D 36 %, eval 26 %, eval_far 59 % | Review disagreements per object (tracks), not per box |
| 2026-12-04 | Tracking for review: greedy centre-distance matching (≤ 1.5 × box diagonal, width ratio 0.5–2), track survives gaps ≤ 3 frames | IoU-based linking fails for fast cars (shift > own width in 0.1 s) | Suspicious track = labellers agree on < 50 % of its frames; one contact-sheet crop per track |
| 2026-12-04 | Review of eval revealed half-car boxes on the large top-down cars (~400 px): boxes cut at tile borders (x = 1024) | Tiling hurts large near objects | Labeller now also runs on the full frame (imgsz 1280) + `drop_contained` (box ≥ 80 % inside a larger one is removed), also across labellers in merge. Re-labelled eval; train clips have cars ≤ ~90 px so they were not re-labelled |
| 2026-12-04 | Manual review eval (1 sheet, 36 suspicious tracks) | 13 false tracks: road barriers, litter on the ground, street lamp + shadow, object on grass, truck part → removed 37 of 890 boxes | — |
| 2026-12-04 | Manual review eval_far (26 sheets, 1232 suspicious tracks) | 37 false tracks (street lamps, motorcycles, signs, slivers next to cars, object on trees) → 86 boxes removed; 16 tracks = real car with a bad box: 27 boxes removed where another box covers the same car, 34 kept as the only box on that car (imprecise) | Long tracks were almost all real cars (missed by one labeller); false positives concentrate in 1–2-frame tracks |
| 2026-12-04 | Manual review train clips | A: 15 false tracks, 128 of 4111 boxes removed (all 4 sheets); B: 222 tracks, 730 of 4049 (all 9 sheets); C: 55 tracks, 248 of 4599 (all 2 sheets); D: 52 tracks, 1476 of 7995 (only sheets 1–2 of 18 = longest tracks) | D partly reviewed: remaining labels may include motorcycles (many in D) |
| 2026-12-04 | Detector size | YOLO11n = 2.6 M params; width 0.125 still 810 k (most params in P5/32) | Custom: no P5/32 level and no C2PSA, Detect on P3/8 + P4/16, width 0.1875, nc 1 → 466,982 params (`configs/yolo11_p34_tiny.yaml`) |
