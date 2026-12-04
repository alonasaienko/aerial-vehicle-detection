| Metric | 0–200 m | 200–400 m |
|---|---|---|
| Detection rate TP / (TP + FN) | 0.81 | 0.30 |
| Precision TP / (TP + FP) | 0.80 | 0.59 |
| False alarms / min (FP × 60 / N_frames) | 364.6 | 110.4 |
| Time to first detection, s (mean) | 0.05 | 0.16 |
| Time to first detection, s (median) | 0.00 | 0.00 |
| mAP@0.5 | 0.78 | 0.32 |
| Time to first detection, s (mean), eval only | 0.06 | — |
| Time to first detection, s (mean), eval_far only | 0.05 | 0.16 |
| FP per minute of video (every frame at 10 fps) | 3646 | 1104 |
| GT boxes | 14240 | 4275 |
| Vehicles detected / never detected | 1271 / 188 | 462 / 567 |

Confidence threshold 0.35 (chosen on train-val by F1), detection = IoU ≥ 0.3, 485 eval frames at 10 fps = 0.81 min.
