"""Full production traffic violation detection & evidence capture pipeline."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from core.config import ensure_directories, load_config, resolve_path
from core.detector import VehicleDetector
from core.evidence import SavedEvidence, save_event_evidence
from core.helmet import BikeHelmetEvaluation, HelmetDetector
from core.plate import PlateReading, PlateRecognizer
from core.rider_association import FrameAssociationResult, RiderAssociator, color_for_bike
from core.tracker import TrackManager, TrackedObject
from core.video_utils import format_video_timestamp, reencode_to_h264
from core.violation_engine import ConfirmedViolationEvent, ViolationEngine
from db.crud import create_violation_with_evidence, upsert_camera, upsert_vehicle
from db.database import get_db_session
from db.init_db import init_database

CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "person": (255, 200, 50),
    "bicycle": (180, 255, 100),
    "motorcycle": (0, 165, 255),
    "car": (80, 220, 80),
    "bus": (220, 140, 40),
    "truck": (190, 90, 220),
}


@dataclass(slots=True)
class PipelineResult:
    """Summary metrics and artifact paths from a full pipeline run."""

    run_id: str
    source_video: str
    annotated_video_path: str
    total_frames: int
    processed_frames: int
    video_fps: float
    stride: int
    device: str
    detector_fps: float
    end_to_end_fps: float
    elapsed_seconds: float
    unique_tracks: int
    vehicle_tracks: int
    motorcycles: int
    events_created: list[str]
    plates_found: int
    plates_recognized: int
    suppressed_by_temporal: int
    suppressed_by_dedupe: int


def _draw_full_annotations(
    frame: np.ndarray,
    tracked_objects: list[TrackedObject],
    assoc: FrameAssociationResult,
    helmet_evals: dict[str, BikeHelmetEvaluation],
    active_bike_violations: dict[str, list[str]],
    video_sec: float,
    wall_ts: datetime,
) -> np.ndarray:
    canvas = frame.copy()

    # Non-motorcycle, non-person vehicles
    for obj in tracked_objects:
        cname = obj.class_name.lower()
        if cname in ("motorcycle", "person"):
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in obj.bbox]
        col = CLASS_COLORS.get(cname, (180, 180, 180))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2)
        lbl = f"{obj.prefixed_id} {obj.class_name} {obj.confidence:.2f}"
        cv2.putText(canvas, lbl, (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)

    # Unbound persons
    for p in assoc.unbound_persons:
        x1, y1, x2, y2 = [int(round(v)) for v in p.bbox]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (140, 140, 140), 1)

    # Motorcycles, bound riders, helmet status, and active violations
    for bike_id, ba in assoc.bike_associations.items():
        v_labels = active_bike_violations.get(bike_id, [])
        col = (0, 60, 255) if v_labels else color_for_bike(bike_id)
        bx1, by1, bx2, by2 = [int(round(v)) for v in ba.bike.bbox]
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), col, 2)

        ev = helmet_evals.get(bike_id)
        h_summary = "Unknown"
        if ev is not None:
            statuses = [r.status for r in ev.head_crop_results if r.status not in ("unknown", "skipped_tiny")]
            if not statuses:
                statuses = [d.label for d in ev.filtered_head_detections]
            if "no_helmet" in statuses:
                h_summary = "NoHelmet"
            elif "helmet" in statuses:
                h_summary = "Helmet"

        lbl = f"{bike_id} motorcycle {ba.bike.confidence:.2f} | R:{ba.smoothed_rider_count} | {h_summary}"
        if v_labels:
            lbl += f" | VIOLATION: {', '.join(v_labels)}"

        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty1 = max(0, by1 - th - 6)
        cv2.rectangle(canvas, (bx1, ty1), (min(canvas.shape[1] - 1, bx1 + tw + 6), ty1 + th + 6), col, -1)
        cv2.putText(canvas, lbl, (bx1 + 3, ty1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        # Rider boxes & helmet boxes
        for rb in ba.riders:
            px1, py1, px2, py2 = [int(round(v)) for v in rb.person.bbox]
            cv2.rectangle(canvas, (px1, py1), (px2, py2), col, 1)
        if ev is not None:
            for r_res in ev.head_crop_results:
                hx1, hy1, hx2, hy2 = r_res.head_crop_box
                hcol = (0, 220, 0) if r_res.status == "helmet" else ((0, 60, 255) if r_res.status == "no_helmet" else (180, 180, 180))
                cv2.rectangle(canvas, (hx1, hy1), (hx2, hy2), hcol, 1)
                if r_res.status not in ("unknown", "skipped_tiny"):
                    cv2.putText(canvas, f"{r_res.status} {r_res.confidence:.2f}", (hx1, max(14, hy1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, hcol, 1)

    hud = f"t={format_video_timestamp(video_sec)} | {wall_ts.strftime('%Y-%m-%d %H:%M:%S')}"
    cv2.rectangle(canvas, (6, 6), (min(canvas.shape[1] - 6, 430), 30), (18, 18, 18), -1)
    cv2.putText(canvas, hud, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def run_full_pipeline(
    video_path: str | Path,
    camera_id: str | None = None,
    video_start_time: datetime | None = None,
    stride_override: int | None = None,
    cfg: dict[str, Any] | None = None,
    progress_callback: Callable[[int, int, float, int, str], None] | None = None,
) -> PipelineResult:
    """Run the complete end-to-end traffic violation pipeline on a video."""
    config = cfg or load_config()
    ensure_directories(config)
    init_database()

    src_path = Path(video_path)
    if not src_path.is_absolute():
        src_path = resolve_path(src_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Video file not found: {src_path}")

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video (corrupt or unsupported format): {src_path.name}")

    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = raw_fps if raw_fps > 1.0 else 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    detector = VehicleDetector(config)
    detector.reset_tracker()
    helmet_detector = HelmetDetector(config)
    plate_recognizer = PlateRecognizer(config)

    trk_cfg = config.get("tracking", {})
    is_cpu = detector.device == "cpu"
    if stride_override is not None:
        stride = max(1, int(stride_override))
    else:
        stride = max(1, int(trk_cfg.get("frame_stride_cpu", 3) if is_cpu else trk_cfg.get("frame_stride_gpu", 1)))
    resize_long_side = int(
        trk_cfg.get("resize_long_side_cpu", 960) if is_cpu else trk_cfg.get("resize_long_side_gpu", 0)
    )

    proj_cfg = config.get("project", {})
    cam_id = camera_id or str(proj_cfg.get("default_camera_id", "CAM_01"))
    cam_name = str(proj_cfg.get("default_camera_name", "Main Junction Camera"))
    cam_loc = str(proj_cfg.get("default_camera_location", "Junction 01"))
    if video_start_time is None:
        raw_start = proj_cfg.get("default_video_start_time")
        video_start_time = datetime.fromisoformat(raw_start) if raw_start else datetime.now()

    run_id = datetime.now().strftime("RUN_%Y%m%d_%H%M%S")
    out_dir = resolve_path(config.get("paths", {}).get("annotated_outputs_dir", "data/outputs/annotated"))
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_out = out_dir / f"{src_path.stem}_{run_id}_raw.mp4"
    final_out = out_dir / f"{src_path.stem}_{run_id}_h264.mp4"

    ret, first_frame = cap.read()
    if not ret or first_frame is None:
        cap.release()
        raise ValueError(f"Video contains no readable frames (corrupt file): {src_path.name}")

    resized_first = detector.resize_frame(first_frame, resize_long_side)
    out_h, out_w = resized_first.shape[:2]
    writer = cv2.VideoWriter(str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open OpenCV VideoWriter for {raw_out}")

    track_mgr = TrackManager(id_prefixes=trk_cfg.get("id_prefixes"))
    associator = RiderAssociator(cfg=config, fps=fps, stride=stride)
    violation_engine = ViolationEngine(cfg=config, fps=fps, stride=stride, run_id=run_id)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_idx = 0
    processed_frames = 0
    total_infer_sec = 0.0
    latest_tracked: list[TrackedObject] = []
    latest_assoc = FrameAssociationResult(bike_associations={}, person_to_bike={}, unbound_persons=[])
    latest_evals: dict[str, BikeHelmetEvaluation] = {}
    confirmed_events: list[ConfirmedViolationEvent] = []
    active_bike_violations: dict[str, list[str]] = {}
    t_start = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            resized = detector.resize_frame(frame, resize_long_side)
            video_sec = frame_idx / fps
            wall_ts = video_start_time + timedelta(seconds=video_sec)

            if frame_idx % stride == 0:
                dets, infer_sec = detector.track_frame(resized)
                total_infer_sec += infer_sec
                processed_frames += 1

                latest_tracked = track_mgr.update(dets, frame_index=frame_idx, video_sec=video_sec)
                latest_assoc = associator.associate(latest_tracked)

                all_bike_boxes = {bid: ba.bike.bbox for bid, ba in latest_assoc.bike_associations.items()}
                latest_evals = {}
                for bid, ba in latest_assoc.bike_associations.items():
                    others = [b for obid, b in all_bike_boxes.items() if obid != bid]
                    ev = helmet_detector.evaluate_bike(resized, ba, other_bike_boxes=others)
                    smoothed = associator.update_fused_rider_count(ba, ev.head_based_count)
                    track_mgr.tracks[bid].max_rider_count = max(track_mgr.tracks[bid].max_rider_count, smoothed)
                    latest_evals[bid] = ev

                    new_events = violation_engine.update(
                        frame=resized,
                        frame_idx=frame_idx,
                        video_sec=video_sec,
                        wall_ts=wall_ts,
                        bike_assoc=ba,
                        helmet_eval=ev,
                    )
                    for nev in new_events:
                        confirmed_events.append(nev)
                        vlist = active_bike_violations.setdefault(bid, [])
                        if nev.violation_type not in vlist:
                            vlist.append(nev.violation_type)

                if progress_callback:
                    elapsed_now = max(1e-3, time.perf_counter() - t_start)
                    progress_callback(
                        frame_idx + 1,
                        max(frame_idx + 1, total_frames),
                        processed_frames / elapsed_now,
                        len(confirmed_events),
                        f"Processed frame {frame_idx + 1}/{total_frames}",
                    )

            annotated = _draw_full_annotations(
                resized,
                latest_tracked,
                latest_assoc,
                latest_evals,
                active_bike_violations,
                video_sec,
                wall_ts,
            )
            writer.write(annotated)
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    if processed_frames == 0:
        raise ValueError(f"No frames could be processed from {src_path.name}")

    reencode_to_h264(raw_out, final_out, remove_raw=True)

    # Plate OCR + Evidence Capture (ONLY on tracks with confirmed violations)
    event_plates: dict[str, PlateReading] = {}
    event_evidence: dict[str, SavedEvidence] = {}
    track_plates: dict[str, PlateReading] = {}
    plates_found = 0
    plates_recognized = 0

    for ev in confirmed_events:
        if ev.track_id not in track_plates:
            snaps = violation_engine.get_track_snapshots(ev.track_id) or [ev.best_snapshot]
            reading = plate_recognizer.recognize_for_track(ev.track_id, snaps)
            track_plates[ev.track_id] = reading
        else:
            reading = track_plates[ev.track_id]

        event_plates[ev.event_id] = reading
        if reading.plate_found:
            plates_found += 1
        if reading.registration_number != "Not Recognized":
            plates_recognized += 1

        saved_ev = save_event_evidence(ev, reading, camera_id=cam_id, cfg=config, video_clip_path=None)
        event_evidence[ev.event_id] = saved_ev

    # Persist to Database
    created_ids: list[str] = []
    with get_db_session() as session:
        upsert_camera(
            session=session,
            camera_id=cam_id,
            name=cam_name,
            location=cam_loc,
            source_path=str(src_path),
            fps=fps,
            video_start_time=video_start_time,
        )

        track_to_db_id: dict[str, int] = {}
        for state in track_mgr.get_vehicle_tracks():
            uid = f"{run_id}_{state.prefixed_id}"
            pr = track_plates.get(state.prefixed_id)
            veh = upsert_vehicle(
                session=session,
                vehicle_uid=uid,
                track_id=state.prefixed_id,
                vehicle_type=state.class_name,
                camera_id=cam_id,
                source_video=src_path.name,
                run_id=run_id,
                first_seen_sec=state.first_seen_sec,
                last_seen_sec=state.last_seen_sec,
                first_seen_ts=video_start_time + timedelta(seconds=state.first_seen_sec),
                last_seen_ts=video_start_time + timedelta(seconds=state.last_seen_sec),
                max_rider_count=state.max_rider_count,
                registration_number=pr.registration_number if pr else "Not Recognized",
                raw_ocr_text=pr.raw_ocr_text if pr else None,
                plate_confidence=pr.ocr_confidence if pr else None,
            )
            track_to_db_id[state.prefixed_id] = veh.id

        for ev in confirmed_events:
            pr = event_plates[ev.event_id]
            se = event_evidence[ev.event_id]
            create_violation_with_evidence(
                session=session,
                violation_data={
                    "event_id": ev.event_id,
                    "camera_id": cam_id,
                    "vehicle_id": track_to_db_id[ev.track_id],
                    "track_id": ev.track_id,
                    "vehicle_type": ev.vehicle_type,
                    "violation_type": ev.violation_type,
                    "registration_number": pr.registration_number,
                    "raw_ocr_text": pr.raw_ocr_text,
                    "ocr_confidence": pr.ocr_confidence,
                    "confidence": ev.confidence,
                    "video_timestamp_sec": ev.video_timestamp_sec,
                    "video_timestamp_str": format_video_timestamp(ev.video_timestamp_sec),
                    "wall_timestamp": ev.wall_timestamp,
                    "frame_index": ev.frame_index,
                    "source": "pipeline",
                    "source_video": src_path.name,
                    "run_id": run_id,
                },
                evidence_data={
                    "original_image_path": se.original_image_path,
                    "annotated_image_path": se.annotated_image_path,
                    "plate_crop_path": se.plate_crop_path,
                    "video_clip_path": se.video_clip_path,
                    "json_record_path": se.json_record_path,
                    "sharpness_score": se.sharpness_score,
                    "metadata_json": se.metadata_json,
                },
            )
            created_ids.append(ev.event_id)

    total_elapsed = time.perf_counter() - t_start
    det_fps = processed_frames / total_infer_sec if total_infer_sec > 0 else 0.0
    e2e_fps = processed_frames / total_elapsed if total_elapsed > 0 else 0.0
    motorcycles = sum(1 for t in track_mgr.tracks.values() if t.class_name.lower() == "motorcycle")

    return PipelineResult(
        run_id=run_id,
        source_video=src_path.name,
        annotated_video_path=str(final_out),
        total_frames=frame_idx,
        processed_frames=processed_frames,
        video_fps=fps,
        stride=stride,
        device=detector.device,
        detector_fps=det_fps,
        end_to_end_fps=e2e_fps,
        elapsed_seconds=total_elapsed,
        unique_tracks=len(track_mgr.tracks),
        vehicle_tracks=len(track_mgr.get_vehicle_tracks()),
        motorcycles=motorcycles,
        events_created=created_ids,
        plates_found=plates_found,
        plates_recognized=plates_recognized,
        suppressed_by_temporal=violation_engine.suppressed_by_temporal,
        suppressed_by_dedupe=violation_engine.suppressed_by_dedupe,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full traffic_ai pipeline on an uploaded video.")
    parser.add_argument("--video", required=True, help="Path to MP4/AVI video")
    parser.add_argument("--camera-id", default=None, help="Camera ID override")
    parser.add_argument("--stride", type=int, default=None, help="Frame stride override")
    args = parser.parse_args()

    res = run_full_pipeline(args.video, camera_id=args.camera_id, stride_override=args.stride)
    print(f"Run ID:            {res.run_id}")
    print(f"Source Video:      {res.source_video}")
    print(f"Annotated H.264:   {res.annotated_video_path}")
    print(f"Device:            {res.device} | stride={res.stride}")
    print(f"Frames:            {res.processed_frames} processed / {res.total_frames} total ({res.video_fps:.1f} FPS)")
    print(f"Elapsed:           {res.elapsed_seconds:.2f}s | Detector FPS: {res.detector_fps:.2f} | E2E Processed FPS: {res.end_to_end_fps:.2f}")
    print(f"Tracks:            {res.unique_tracks} total ({res.vehicle_tracks} vehicles, {res.motorcycles} motorcycles)")
    print(f"Events Created:    {len(res.events_created)} -> {res.events_created}")
    print(f"Suppressed:        temporal={res.suppressed_by_temporal}, dedupe={res.suppressed_by_dedupe}")
    print(f"Plates:            found={res.plates_found}, recognized={res.plates_recognized}")


if __name__ == "__main__":
    main()
