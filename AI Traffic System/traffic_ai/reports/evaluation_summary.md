# Evaluation Summary (Measured Results Only)

All metrics below are directly measured from outputs saved in `reports/` and `data/traffic_ai.db` on `Intel(R) Core(TM) i5-8265U` (CPU-only, `15.85 GB` RAM, `CUDA available: False`). No numbers have been fabricated.

---

## 1. Detector Benchmark (`imgsz=960`, `stride=2`, CPU)
From Phase 2 pre-benchmark across `clip1.mp4`, `clip2.mp4`, and `clip3.mp4`:

| Model | `clip1.mp4` (115 proc frames) | `clip2.mp4` (187 proc frames) | `clip3.mp4` (92 proc frames) |
|---|---|---|---|
| `yolo11n.pt` | `6.01 FPS` (`19.14s`) | `7.07 FPS` (`26.47s`) | `6.85 FPS` (`13.43s`) |
| `yolo11s.pt` (selected) | `2.94 FPS` (`39.07s`) | `2.92 FPS` (`64.14s`) | `2.62 FPS` (`35.16s`) |

---

## 2. Helmet Random Sample Check (`SEED=2026`, 24 Crops Across `clip1`–`clip3`, `conf=0.35`)
- **Total bound rider head crops**: `595`
- **Skipped (`< 24px` `min_crop_size_px`)**: `0` (`0.00%`)
- **`head_crop` detections**: `10 / 24` (`41.7%`) classified, `14 / 24` (`58.3%`) `unknown`
- **`bike_rider_crop` detections**: `6 / 24` (`25.0%`) classified, `18 / 24` (`75.0%`) `unknown`

---

## 3. Full Production Pipeline Runs (`stride=3`, CPU)

| Metric | `clip4.mp4` (`640x480`, `25.0 FPS`) | `clip2.mp4` (`478x850`, `30.0 FPS`) | Combined |
|---|---|---|---|
| Total / Processed Frames | `805` / `269` | `374` / `125` | `1,179` / `394` |
| Wall-Clock Elapsed | `706.31 s` | `171.41 s` | `877.72 s` |
| Detector FPS (processed) | `1.29 FPS` | `2.13 FPS` | — |
| End-to-End Processed FPS | `0.38 FPS` | `0.73 FPS` | **`0.45 FPS` avg** (`394 / 877.72s`) |
| Vehicle / Motorcycle Tracks | `63` vehicles (`29` bikes) | `11` vehicles (`5` bikes) | `74` vehicles (`34` bikes) |
| Confirmed Events Created | `5` (`No Helmet`) | `1` (`No Helmet`) | **`6` (`Pending Review`)** |
| Suppressed (Temporal / Dedupe) | `46` / `177` | `10` / `85` | `56` / `262` |
| Plates Detected (`plate_crop`) | `0 / 5` (`0.0%`) | `1 / 1` (`100.0%`) | **`1 / 6` (`16.7%`)** |
| Plates Recognized vs `"Not Recognized"` | `0` / `5` | `0` / `1` (raw `'Ts 0 F4b7z'`, conf `0.347`) | **`0 / 6` read (`100.0%` `"Not Recognized"`)** |

---

## 4. `eval/evaluate.py` Status (Ground Truth Missing)
Running `python -m eval.evaluate --fps 0.45` detected no `eval/ground_truth.csv` file, printed setup instructions for `eval/ground_truth_template.csv`, and reported only DB-measured figures (`Total system events: 6`, `Plate detection rate: 1/6 (16.7%)`, `Unreadable plates: 6/6 (100.0%)`, `Average API latency: 0.00 ms`). Precision, recall, F1, ID-switch estimate, and ground-truth OCR accuracy are **not reported** because manual ground-truth labels have not been supplied yet.
