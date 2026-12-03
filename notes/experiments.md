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
