# AI-Powered Traffic Violation Detection & Evidence Capture

A local-first computer-vision prototype for detecting two-wheeler traffic violations (**No Helmet** and **Triple Riding**), capturing verifiable photographic and metadata evidence, extracting Indian license plate text where legible, and routing every incident to human reviewers (`Pending Review` by default — never auto-issuing fines or declaring guilt).

---

## Problem Statement
Manual CCTV review does not scale across dense urban junctions, while naive single-frame detectors create high false-positive rates from ID switches, bystanders near motorcycles, or illegible plates. This prototype enforces geometric rider association, temporal $N$-of-$M$ validation, multi-level deduplication, strict `"Not Recognized"` handling on uncertain plates, and mandatory human-in-the-loop verification.

---

## System Architecture

```text
Video Input (MP4/AVI)
  └─> OpenCV Frame Sampling (stride=3 on CPU, long-side cap 960px)
        └─> Vehicle & Person Detection + ByteTrack (yolo11s.pt -> BIKE_001, CAR_001, PER_001)
              └─> Geometric Rider Association (IoP, expanded box, vertical check, tie-break)
                    └─> Helmet Detection (nnsohamnn YOLO11s on head + bike crops) + Tightened Head-Count Fusion
                          └─> Violation Engine (N-of-M temporal window, cooldown/spatial dedupe, "unknown" ignored)
                                ├─> [No Violation] -> annotated output only
                                └─> [Violation Confirmed]
                                      ├─> Clearest-frame selection (sharpness * sqrt(area) * conf)
                                      ├─> Plate Detection + EasyOCR (upscale/denoise + Indian regex + voting)
                                      ├─> Evidence Capture (orig crop, annot frame, plate crop, JSON record)
                                      └─> SQLite / Postgres DB (Pending Review) -> Streamlit Dashboard
```

---

## Stack
- **Language**: Python 3.12 (`3.10+` compatible)
- **Detection & Tracking**: Ultralytics YOLO (`yolo11s.pt` + ByteTrack via `lap`)
- **Helmet Detection**: Pre-trained local YOLO11s (`nnsohamnn/helmet-detection-yolo11`)
- **Plate Detection & OCR**: Pre-trained local YOLOv8n (`Koushim/yolov8-license-plate-detection`), EasyOCR `1.7.2` (primary local), optional Plate Recognizer REST API fallback
- **Video Processing**: OpenCV + bundled `ffmpeg` (`imageio-ffmpeg`, `libx264` `yuv420p` `+faststart` for browser playback)
- **Database**: SQLAlchemy 2.x + SQLite (Postgres-swappable via `DATABASE_URL`)
- **Dashboard & Charts**: Streamlit + Plotly

---

## Installation

```powershell
cd traffic_ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Initialize the database and directories:
```powershell
python -m db.init_db
```

---

## API & Security Setup (`.env`)
Edit `traffic_ai/.env` (never commit `.env` to git):
- `DATABASE_URL`: defaults to `sqlite:///./data/traffic_ai.db` (swap to `postgresql+psycopg2://...` for PostgreSQL).
- `REVIEWER_PASSWORD`: **Required to unlock the Verification page.** The gate fails closed — if `REVIEWER_PASSWORD` is unset or empty, Verification refuses access.
- `PLATE_RECOGNIZER_API_TOKEN` *(optional)*: Set only if enabling `use_plate_recognizer_fallback: true` in `config.yaml`. Per Rule 6, cloud APIs are never called per-frame — only on cropped images of tracks with confirmed violations, capped at `max_api_calls_per_track` (`2`) and cached per track.

---

## How to Run

1. **Run unit tests**:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```
2. **Run full pipeline from CLI on any MP4/AVI**:
   ```powershell
   .\.venv\Scripts\python.exe -m core.pipeline --video data/uploads/clip4.mp4 --stride 3
   ```
3. **Launch the Streamlit Dashboard**:
   ```powershell
   .\.venv\Scripts\streamlit.exe run app/Home.py --server.port 8501
   ```
4. **Run Evaluation Script**:
   ```powershell
   .\.venv\Scripts\python.exe -m eval.evaluate --ground-truth eval/ground_truth.csv
   ```
5. **Cleanup Expired Evidence (`retention_days` in `config.yaml`)**:
   ```powershell
   .\.venv\Scripts\python.exe -c "from core.evidence import cleanup_expired_evidence; print('Deleted:', cleanup_expired_evidence())"
   ```

---

## Database Schema
1. **`cameras`**: `id`, `camera_id` (unique), `name`, `location`, `source_path`, `fps`, `video_start_time`, `created_at`
2. **`vehicles`**: `id`, `vehicle_uid` (unique), `track_id`, `vehicle_type`, `camera_id` (FK), `source_video`, `run_id`, `first_seen_sec`, `last_seen_sec`, `first_seen_ts`, `last_seen_ts`, `max_rider_count`, `registration_number`, `raw_ocr_text`, `plate_confidence`, `created_at`
3. **`violations`**: `id`, `event_id` (unique), `camera_id` (FK), `vehicle_id` (FK), `track_id`, `vehicle_type`, `violation_type`, `registration_number`, `raw_ocr_text`, `ocr_confidence`, `confidence`, `video_timestamp_sec`, `video_timestamp_str`, `wall_timestamp`, `frame_index`, `verification_status` (always starts `"Pending Review"`), `source`, `source_video`, `run_id`, `created_at`
4. **`evidence`**: `id`, `event_id` (FK, unique), `original_image_path`, `annotated_image_path`, `plate_crop_path`, `video_clip_path`, `json_record_path`, `sharpness_score`, `metadata_json`, `created_at`
5. **`verification`**: `id`, `event_id` (FK), `decision`, `previous_status`, `corrected_registration`, `reviewer_name`, `notes`, `verified_at`

---

## Models, APIs & Libraries Used (with Licenses)

| Component | Source / Package | License |
|---|---|---|
| Vehicle & person detection + ByteTrack | Ultralytics `yolo11s.pt` (`ultralytics`, `lap`) | AGPL-3.0 |
| Helmet / No-Helmet detection | Hugging Face `nnsohamnn/helmet-detection-yolo11` (`yolov11s(80 epochs).pt`) | MIT |
| License plate detection | Hugging Face `Koushim/yolov8-license-plate-detection` (`best.pt`) | MIT |
| Local OCR | `easyocr` (`1.7.2`) | Apache-2.0 |
| Optional OCR cloud fallback | Plate Recognizer API (disabled by default) | Commercial SaaS (optional) |
| Video I/O & H.264 encoding | `opencv-python`, `imageio-ffmpeg` (`ffmpeg` LGPL/GPL build) | Apache-2.0 / LGPL-GPL |
| Deep learning runtime | `torch`, `torchvision`, `huggingface_hub` | BSD-3 / Apache-2.0 |
| Persistence & UI | `SQLAlchemy`, `PyYAML`, `python-dotenv`, `streamlit`, `plotly`, `pandas`, `pytest` | MIT / Apache-2.0 / BSD |

---

## Known Limitations (Directly Observed)
1. **CPU Throughput (`~1.3–2.9 FPS`)**: Tested on an `Intel(R) Core(TM) i5-8265U` CPU (no CUDA GPU). Detector-only speed at `imgsz=960` was `2.62–2.94 FPS` (`yolo11s`), and full pipeline end-to-end processed FPS including helmet crops, H.264 re-encoding, and OCR was `0.38 FPS` on `clip4.mp4` (`706.31s` for `269` processed frames) and `0.73 FPS` on `clip2.mp4` (`171.41s` for `125` processed frames) at `stride=3`.
2. **Helmet Model Recall on Rear-View CCTV**: On a fixed-seed random sample of 24 rider head crops across `clip1`–`clip3` at `conf=0.35`, `nnsohamnn` returned `unknown` on `14/24` (`58.3%`), mostly rear-facing dark helmets. Real `No Helmet` violations WERE observed and logged on bare-headed riders in `clip4.mp4` (`5` events) and `clip2.mp4` (`1` event), and the hard rule ensures `"unknown"` never creates violations.
3. **Merged Tandem Riders & Triple-Riding Recall**: When riders sit closely inline (e.g., driver + pillion in `clip2.mp4`, or the 3-rider bike `BIKE_004` in `clip4.mp4`), `yolo11s` frequently merges multiple people into 1–2 `person` boxes. In `clip4.mp4`, `BIKE_004` briefly reached `person_count=3` (`f=64`), but mode smoothing + `N`-of-`M` temporal validation kept `Triple Riding` from firing (`0` real Triple Riding events logged; Triple Riding trigger logic is verified via synthetic unit test).
4. **OCR Accuracy on Small / Tilted Plates**: In low-resolution 2015 CCTV (`clip4.mp4`, `640x480`), `0/5` plates were detected (`0%`). In `clip2.mp4` (`478x850`), `1/1` plate (`TS 09 PA6672`) was accurately cropped by the plate detector, but EasyOCR read `"Ts 0 F4b7z"` (`conf=0.347 < 0.45`), so the validator correctly stored `"Not Recognized"` (`100%` unreadable across the 6 production events).
5. **Evidence Video Clips Skipped**: Still evidence images (`_orig.jpg`, `_annot.jpg`, `_plate.jpg`) and JSON records are saved per event, and full-length annotated H.264 videos are generated; 6-second per-event video clips (`3s pre + 3s post`) were skipped per cut-order/time priority.
6. **Ground Truth CSV Not Yet Populated**: `eval/ground_truth.csv` is not yet labeled by hand, so precision/recall/F1 and ground-truth OCR accuracy are not reported until a human fills in `eval/ground_truth_template.csv`.
