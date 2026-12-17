# Phase 2 Gate Report — Detector Benchmark & Rider Association

## Pre-Phase 2: `yolo11n` vs `yolo11s` at `imgsz=960` (CPU, `stride=2`)

| Model | `clip1.mp4` (Crowded, 115 proc frames) | `clip2.mp4` (Sparse close-up, 187 proc frames) | `clip3.mp4` (Crowded, 92 proc frames) |
|---|---|---|---|
| `yolo11n.pt` | **6.01 FPS** (`19.14s`) — person:627, car:269, motorcycle:137, truck:51, bus:1 | **7.07 FPS** (`26.47s`) — person:283, motorcycle:210, car:22, truck:12, bicycle:8, bus:1 | **6.85 FPS** (`13.43s`) — person:415, car:221, motorcycle:107, truck:50 |
| `yolo11s.pt` | **2.94 FPS** (`39.07s`) — person:759, car:379, motorcycle:198, truck:25, bus:1 | **2.92 FPS** (`64.14s`) — person:334, motorcycle:240, car:30, truck:25 | **2.62 FPS** (`35.16s`) — person:533, car:313, motorcycle:171, truck:30 |

### Recommendation
- **Selected Model & Settings**: `yolo11s.pt` at `imgsz: 960`, `conf_threshold: 0.35`, `frame_stride_cpu: 2` (updated in `config.yaml`).
- **Why**: Across crowded traffic (`clip1`, `clip3`), `yolo11s` detects **45–60% more motorcycles** (`198` vs `137` in `clip1`; `171` vs `107` in `clip3`) and roughly **halves false `truck` misclassifications** (`25` vs `51` in `clip1`; `30` vs `50` in `clip3`). On `clip2`, `yolo11s` at `960` also keeps `BIKE_001` continuously detected (`240` boxes) instead of dropping out at close range. Although CPU speed drops from ~6.6 FPS to ~2.8 FPS, missed motorcycles directly break downstream rider association and violation detection. (`yolo11n.pt` remains available via one line in `config.yaml` if faster CPU throughput is needed.)
- **Saved Montages**:
  - `reports/detector_cmp_clip1_yolo11n.png`, `reports/detector_cmp_clip1_yolo11s.png`
  - `reports/detector_cmp_clip2_yolo11n.png`, `reports/detector_cmp_clip2_yolo11s.png`
  - `reports/detector_cmp_clip3_yolo11n.png`, `reports/detector_cmp_clip3_yolo11s.png`

---

## Phase 2: Rider Association Results
- **Unit Tests (`pytest -v`)**: `9 passed in 6.01s` (`tests/test_smoke.py`, `tests/test_phase1.py`, `tests/test_phase2.py`).
- **Crowded Clip (`clip1.mp4`)**:
  - Debug H.264 video: `data/outputs/annotated/clip1_phase2_debug_20261128_114719_h264.mp4`
  - Montage: `reports/phase2_clip1_montage.png`
  - `115` processed / `230` total frames (`stride=2`), `2.24` detector FPS, `11` motorcycle tracks, `11` bound person tracks, `27` unbound person tracks.
  - Max smoothed rider counts: `1` for `BIKE_001, 002, 006, 007, 008, 009, 010`; `0` for `BIKE_003, 004, 005, 011`.
- **Sparse Clip (`clip2.mp4`)**:
  - Debug H.264 video: `data/outputs/annotated/clip2_phase2_debug_20261128_114824_h264.mp4`
  - Montage: `reports/phase2_clip2_montage.png`
  - `187` processed / `374` total frames (`stride=2`), `2.07` detector FPS, `8` motorcycle tracks, `7` bound person tracks, `20` unbound person tracks.
  - Max smoothed rider counts: `1` for `BIKE_001, 002, 004, 005, 006`; `0` for `BIKE_003, 007, 008`.

### Observed Errors (Honest Audit)
1. **Bystander / Wrong-Bike Person Bound (`clip1.mp4`, `f=183`)**: On `BIKE_008` (orange scooter in center lane), a second person riding an occluded vehicle directly ahead along the camera line-of-sight overlapped into `BIKE_008`'s expanded box (`iop=0.38`), pushing `raw=2` on that frame. Temporal mode smoothing (`rider_count_window_seconds: 0.8`) kept `smoothed=1`.
2. **Real Rider Missed (`clip1.mp4`, `f=183` & `f=91`)**: At `f=183` bottom-left (`BIKE_010`), only the scooter's rear wheel/taillight is in frame so `raw=0` for that frame. At `f=91`, an adjacent motorcycle left of `BIKE_001` was not detected by `yolo11s`, leaving its two riders `[unbound]`.
3. **Overlapping Riders Merged (`clip2.mp4`, `f=74..373`)**: `BIKE_001` visibly carries **2** people (driver + pillion), but from the rear 3/4 view `yolo11s` outputs **1 merged `person` box**, yielding `riders=1`. This confirms the limitation noted in `AGENTS.md` that overlapping riders frequently merge into a single detection.

## Honesty Clause
- **What works**: Configurable 3-rule geometric binding (`iop >= 0.18`, bottom-center inside expanded bike box, vertical position above lower bike region), best-score tie-breaking, processed-frame mode smoothing, and shared-color + connector-line debug overlay (`core/rider_association.py`).
- **What is flaky**: Crowded inline overlap can briefly bind a person from an occluded ahead bike (`clip1 f=183`), and closely aligned driver+pillion pairs merge into 1 person box (`clip2`). CPU FPS with `yolo11s` @ `960` is `~2.1–2.9 FPS`.
- **What could not be verified yet**: Triple-riding (`>2` riders) recall on a real 3-rider clip (none of `clip1/clip2/clip3` tested so far showed a 3-person-box motorcycle), helmet inference (Phase 3), and plate OCR (Phase 5).
