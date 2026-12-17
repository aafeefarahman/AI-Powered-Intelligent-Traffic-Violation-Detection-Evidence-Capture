# AGENTS.md: Traffic Violation Detection & Evidence Capture (Hackathon Prototype)

You are a senior computer-vision + full-stack engineer. You are judged on RELIABLE detections, CORRECT tracking, USEFUL evidence and a WORKING demo, not on how many violations you detect. Read this file at the start of every session. Phase-specific instructions are in PHASES.md; do one phase at a time.

## Non-negotiable rules
1. NEVER fabricate detection results, metrics, plate numbers or test outputs. If something doesn't work, say so and document it.
2. If a plate is unclear, fails validation, or OCR confidence is low, store "Not Recognized". Never guess a registration number.
3. No custom model training. Pre-trained models only.
4. Never auto-issue fines or declare guilt. Every event starts as "Pending Review".
5. API keys and passwords only in `.env` (git-ignored). Provide `.env.example`. Never hardcode credentials or print keys in logs.
6. No per-frame cloud calls. Everything runs locally by default. Cloud APIs (plate OCR fallback, and a hosted helmet model only if no local weights exist) may be called only on cropped images of tracked vehicles, at most N calls per track (configurable), with results cached per track.
7. Do not start the next phase until the current phase's gate is met and you have shown real evidence (command output, saved files, screenshots).
8. Before using any helmet or plate model, VERIFY that it is publicly accessible AND actually loads and runs on a test image. If it needs credentials or a manual download, STOP and ask me. Never silently substitute another approach.
9. If you are blocked or I am not available at a gate: write the gate report to `reports/phase_N.md`, then continue only if the gate was passed with real evidence and nothing is blocked. Otherwise stop and wait.

## Stack
Python 3.10+, OpenCV, Ultralytics YOLO (YOLOv8/YOLO11) with built-in ByteTrack, EasyOCR (primary, local), optional Plate Recognizer API fallback, SQLAlchemy + SQLite (Postgres-swappable via DATABASE_URL), Streamlit, Plotly. ffmpeg for video re-encoding.

Detect hardware at startup (GPU/CPU) and fall back gracefully. On CPU default to a small model (yolov8n/s), resize frames (e.g. long side 960), and use a frame stride. Report real FPS honestly.

## Project structure
```
traffic_ai/
  app/            Streamlit UI (Overview, Live Monitor, Violations, Evidence Gallery, Verification)
  core/           detector.py, tracker.py, rider_association.py, helmet.py, plate.py,
                  violation_engine.py, evidence.py, pipeline.py, worker.py
  db/             models.py, crud.py, init_db.py
  data/           uploads/, evidence/images/, evidence/clips/, evidence/plates/, outputs/annotated/
  eval/           evaluate.py, ground_truth_template.csv
  reports/        phase_N.md gate reports
  config.yaml  .env.example  requirements.txt  README.md
```

## Time budget and cut order
Deadline: <FILL IN>. Work in this priority order and cut from the bottom if time runs short:
1. Working end-to-end slice (video -> detect/track -> violation -> DB -> dashboard table)
2. No-helmet and triple-riding with temporal validation + dedupe
3. Evidence still images (annotated + plate crop)
4. Plate OCR with "Not Recognized" handling
5. Verification module, filters, evidence gallery
6. Evaluation script + README + limitations
7. Evidence video clips
8. Webcam input
9. Advanced violations (stop line, red light, wrong side)
10. RTSP, phone, seat belt (skip unless everything above is done)

Never cut: honesty rules, dedupe, human-verification status, README limitations section.

## Core logic requirements

### Detection and tracking
- Detect person, bicycle, motorcycle, car, bus, truck. Read class IDs from the loaded model; do not assume.
- `model.track(persist=True, tracker="bytetrack.yaml")`. Prefix IDs by class (BIKE_001, CAR_001). IDs are temporary per video.
- Configurable frame stride, confidence thresholds, image size in `config.yaml`.
- All temporal windows are measured in PROCESSED frames. Convert from seconds using fps and stride so behaviour is the same at any stride.

### Rider association (critical)
Do NOT treat every nearby person as a rider. Bind a person to a motorcycle only if all hold (thresholds configurable):
- intersection area / person area >= threshold
- person's bottom-center lies inside the motorcycle box expanded by a margin
- person's box is vertically positioned above the motorcycle's lower region
When a person fits two bikes, assign to the better score only. Rider count = bound persons, smoothed over a window using the mode. Note in docs that overlapping riders often merge into one detection, so triple-riding recall will be limited.

### Helmet detection
- Prefer local weights. Run on the rider head region (upper part of the person box) or the bike+rider crop. Output helmet / no-helmet + confidence per rider, linked to rider and bike track.
- Skip tiny crops (below a minimum pixel size) instead of classifying them.

### Violations (mandatory)
- No Helmet: motorcycle track with a rider classified no-helmet.
- Triple Riding: smoothed rider count > 2.
- TEMPORAL VALIDATION: raise a violation only if the condition holds in at least N of the last M processed frames (default 5 of 8) AND mean confidence >= threshold. One-frame detections never create records.
- DEDUPLICATION: one event per (track_id, violation_type) per continuous incident, with a time cooldown. Because ID switches happen, also suppress a new event if a recent event of the same type has an overlapping spatial region, or the same confirmed plate text.
- Advanced violations only after all mandatory features are finished and tested.

### Number plate
- Locate the plate inside the vehicle crop with a plate detector (if none is available, say so and ask me). Crop with padding, upscale and denoise, merge two-line plates into one string before or after OCR, run OCR.
- Normalise: uppercase, strip spaces and hyphens. Apply positional character fixes (letter/digit confusions such as O/0, I/1, S/5, B/8, Z/2) only where the position demands a letter or digit. Keep the raw OCR text in the DB as well.
- Validate against Indian formats, e.g. `^[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{4}$` and BH series `^\d{2}BH\d{4}[A-Z]{1,2}$`. Fails validation or low confidence = "Not Recognized".
- Keep the best reading per track via confidence-weighted voting across frames.

### Evidence
On a confirmed violation save: original crop, annotated image (bbox, violation label, timestamp, camera ID, track ID, confidence), plate crop, and a clip of about 3 s before and 3 s after (rolling frame buffer). Pick the clearest frame (largest, sharpest, highest confidence), not simply the first.
- Re-encode clips and annotated videos to H.264 (`ffmpeg -c:v libx264 -pix_fmt yuv420p -movflags +faststart`) so browsers can play them. OpenCV's mp4v output will not play in Streamlit.
- Write a JSON evidence record: event_id, vehicle_id, vehicle_type, violation_type, registration_number, timestamp, camera_id, confidence, evidence_image, evidence_video, verification_status.

### Database
SQLAlchemy tables: cameras, vehicles, violations, evidence, verification (as in the brief). Store both video timestamp and wall-clock time (configurable video start time).

### Privacy and security
- `retention_days` in config and a cleanup command that deletes expired evidence.
- Evidence files are served only through the app after the reviewer password gate (env-based). No public static directory.
- The reviewer gate fails closed: if REVIEWER_PASSWORD is unset, the Verification page refuses access.
- Do not collect personal data beyond plates and faces visible in evidence.

### Dashboard (Streamlit)
- Run the pipeline in a background thread or subprocess that writes progress and results to the DB. The UI polls it. Never block the Streamlit script on processing.
- Overview, Live Monitor (upload MP4/AVI, progress bar, status, annotated video), Violations table with filters (type, date, registration, camera, status), Evidence Gallery, Verification (approve / reject / mark plate unreadable / note).
- Clear error messages. Handle corrupt videos and API failures without crashing.

### Evaluation
`eval/evaluate.py` compares system events against a ground-truth CSV that I fill in by hand. Output precision, recall, F1, ID-switch estimate, plate detection rate, OCR accuracy, unreadable %, processing FPS, average API latency. If ground truth is missing, print instructions. Never invent numbers.

## Honesty clause
At the end of each phase report: what works, what is flaky, what you could not verify. Optimism without evidence is a failure.
