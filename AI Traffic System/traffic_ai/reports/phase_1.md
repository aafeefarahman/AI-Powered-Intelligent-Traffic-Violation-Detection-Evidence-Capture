# Phase 1 Gate Report — Thin End-to-End Slice

## Clip & Runtime Metrics
- **Input Clip**: `data/uploads/clip2.mp4` (`30.0 FPS`, `374` total frames, `478x850`, `~12.5s`)
- **Device & Config**: `cpu` (`Intel(R) Core(TM) i5-8265U`), `yolo11n.pt` + ByteTrack (`bytetrack.yaml`), `frame_stride=2`, `imgsz=640`, `conf_threshold=0.35`
- **Processed Frames**: `187` of `374`
- **Baseline Detector FPS**: **5.66 FPS** (inference-only on processed frames); **4.16 FPS** end-to-end (processed frames including read/draw/encode)
- **Unique Tracks**: `35` total (`11` vehicles: `BIKE_001`–`BIKE_006`, `TRK_001`–`TRK_003`, `CAR_001`–`CAR_002`)
- **Smoke-Test DB Event**: `EVT_RUN_20261128_112944_0001` (`source="smoke_test"`, `track_id="BIKE_001"`, `vehicle_type="motorcycle"`, `violation_type="Smoke Test (Motorcycle Track)"`, `verification_status="Pending Review"`)

## Output Files & Tests
- **Annotated H.264 MP4**: `data/outputs/annotated/clip2_RUN_20261128_112944_h264.mp4` (`3,330,548` bytes, `374` frames, `30.0 FPS`)
- **Inspection Montage**: `reports/phase1_track_montage.png`
- **UI Screenshot**: `reports/phase1_ui.png`
- **Pytest**: `6 passed in 8.77s` (`tests/test_smoke.py` + `tests/test_phase1.py`)

## Eyeballed ID Stability (3 Visible Vehicles / Tracked Actors in `clip2.mp4`)
1. **Foreground Red Motorcycle (`BIKE_001`)**: Stable `BIKE_001` across `f=0..90` (`0.00s–3.07s`, **0 ID switches** while detected). However, from `f=120` to `f=330` as the camera got very close to the rear wheel/tail, `yolo11n` dropped the `motorcycle` detection completely even though the motorcycle remained in frame.
2. **Foreground Pillion Rider (`PER_001`)**: Tracked continuously as `PER_001` across `f=0` through `f=330` (**0 ID switches**).
3. **Foreground White SUV (`CAR_001`, entering right at `f=300`)**: Tracked stably as `CAR_001` from `9.53s` to `10.47s` (**0 ID switches** while visible). *(Also observed: foreground driver switched once from `PER_005` at `f=30` to `PER_011` at `f=180..330` after full occlusion behind the pillion; an ahead 3-wheeler auto-rickshaw was misclassified as `truck` `TRK_002` at `f=60`.)*

## Browser Verification
- Opened `http://localhost:8501`:
  - `Events Table (Database)` displayed `EVT_RUN_20261128_112944_0001` clearly labeled `source=smoke_test` with `status=Pending Review`.
  - `<video>` played `clip2_RUN_20261128_112944_h264.mp4` cleanly from `0:00 / 0:12` to `0:12 / 0:12` (`206 Partial Content`, `video/mp4`).

## Honesty Clause
- **What works**: Full thin slice (`core/detector.py`, `core/tracker.py`, `core/video_utils.py`, `core/pipeline.py`, `app/Home.py`) runs on `clip2.mp4`, writes H.264 MP4 playable in Streamlit/browser, assigns class-prefixed temporary IDs, and logs clearly labeled `source=smoke_test` rows to SQLite.
- **What is flaky**: `yolo11n` at `conf=0.35` loses the `motorcycle` bounding box when the camera gets very close to the rear of the bike (`f=120..330` in `clip2.mp4`), and misclassifies an Indian auto-rickshaw as `truck` (`TRK_002`). `ultralytics` also auto-installed `lap-0.5.14` on first `track()` run (now added to `requirements.txt`).
- **What could not be verified yet**: `clip1.mp4` and `clip3.mp4` tracking stability, rider-to-bike geometric binding (Phase 2), helmet detection (Phase 3), and plate OCR (Phase 5).
