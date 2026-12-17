# PHASES.md: give these to the agent one at a time

Each phase says what to build and what the gate is. The agent must follow AGENTS.md throughout. Do not start a phase until I say "Proceed with Phase N only".

---

## Kickoff (already done; do not repeat)

Read AGENTS.md fully. Before writing any code:
1. Propose the exact models for vehicle detection, helmet detection and plate detection, and verify each one loads and runs on a test image. State where each comes from (URL, license) and whether it runs locally.
2. Detect and report my hardware (GPU/CPU, RAM).
3. List everything you need from me: API keys, sample videos, model downloads, ground truth labelling.
4. Show your plan and the cut order from AGENTS.md as you understand it.
Then wait for my go-ahead.

---

## Phase 0: Scaffold
Create the project structure, venv, `requirements.txt`, `config.yaml`, `.env.example`, `.gitignore` (including `.env`, `data/`), DB init.
Gate: `python -c "import app, core, db"` works, DB file is created, `pytest` (even one smoke test) passes. Show the output.

## Phase 1: Thin end-to-end slice (do this before going deep)
Build the smallest version of the whole pipeline: read a sample video, detect + track vehicles, write an annotated MP4 (H.264), create ONE placeholder-free violation path (for example, motorcycle track present for N frames logged as a test event flagged `source=smoke_test`), save a DB row, show it in a minimal Streamlit table.
Gate: annotated video plays in the browser; track IDs stay stable for visible vehicles (report how many ID switches you observed by eyeballing 3 vehicles); DB row appears in the UI. Show screenshots and files. Remove or clearly label smoke-test events afterwards. Also report baseline detector FPS on one clip.

## Phase 2: Rider association
Implement the rule set from AGENTS.md with configurable thresholds. Add a debug overlay that draws a line or shared colour from each rider to their bike.
Gate: debug video on at least two clips with crowded and sparse scenes. Report cases where a bystander is wrongly bound and where a real rider is missed.

## Phase 3: Helmet detection
Integrate the verified helmet model per AGENTS.md rules 6 and 8. Link per-rider results to bike tracks.
Gate: show real helmet and no-helmet crops with confidences, and an honest list of failure cases (distance, night, turbans or caps, occlusion). No cherry-picking: show a random sample, not only the good ones.

## Phase 4: Violation engine
Implement No Helmet and Triple Riding with temporal validation, spatial/time dedupe and cooldown. All windows in processed frames derived from seconds.
Gate: events log for a full video with timestamps, no duplicate events for one continuous incident, and a count of events suppressed by the temporal filter. Show one case where a single-frame detection was correctly ignored.

## Phase 5: Plate detection and OCR
Plate detector, crop, upscale/denoise, OCR, normalisation, validation, multi-frame voting. Only run on tracks with a confirmed violation, within the API call cap.
Gate: show at least 10 plate crops with raw text, normalised text, confidence and final result, including "Not Recognized" cases. Report the share of plates found vs read. Do not tune thresholds to make results look good without telling me.

## Phase 6: Evidence capture and DB writes
Clearest-frame selection, annotated image, plate crop, H.264 clip (3 s before / 3 s after), JSON record, DB rows across all tables.
Gate: files on disk, rows in DB, one clip that plays in the browser, `retention_days` cleanup command tested on a dummy file.

## Phase 7: Full dashboard
All five sections, filters, verification with the password gate (fails closed), background worker with polling progress, clear error handling. Evidence is served through the app only.
Gate: walkthrough screenshots of each page, a corrupt-video upload producing a clean error, and a verification action persisted in the DB.

## Phase 8: Evaluation, limitations, README
`eval/evaluate.py`, `ground_truth_template.csv`, README (overview, problem, architecture, stack, install, API setup, how to run, DB schema, known limitations, every model/API/library used with license).
Gate: evaluate.py runs on my ground-truth file and prints metrics; if the file is missing it prints instructions. The limitations section is based on what you actually observed, not generic text.

## Phase 9 (optional): Advanced violations
Only if all earlier gates passed. Virtual stop line and red light (needs signal state evidence), wrong-side via direction vector in `config.yaml`. Each must have its own gate with real examples and failure cases. Skip phone and seat belt unless I ask.

---

## Between phases (use anytime)
- "Status": report what works, what is flaky, what is unverified, and time spent against the budget.
- "Cut": apply the next item in the cut order and tell me what is dropped.
- "Reproduce": give the exact commands to reproduce your last gate evidence from a clean checkout.