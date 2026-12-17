"""Evidence capture: clearest still crops, annotated frames, JSON records, and retention cleanup."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.config import ensure_directories, load_config, resolve_path
from core.plate import PlateReading
from core.video_utils import format_video_timestamp
from core.violation_engine import ConfirmedViolationEvent


@dataclass(slots=True)
class SavedEvidence:
    """Paths and metadata written to disk for a single violation event."""

    original_image_path: str | None
    annotated_image_path: str | None
    plate_crop_path: str | None
    video_clip_path: str | None
    json_record_path: str
    sharpness_score: float
    metadata_json: str


def _compute_union_crop_box(
    bike_bbox: tuple[float, float, float, float],
    rider_bboxes: list[tuple[float, float, float, float]],
    frame_shape: tuple[int, ...],
    pad_ratio: float = 0.15,
) -> tuple[int, int, int, int]:
    h_img, w_img = frame_shape[:2]
    all_b = [bike_bbox, *rider_bboxes]
    ux1 = min(b[0] for b in all_b)
    uy1 = min(b[1] for b in all_b)
    ux2 = max(b[2] for b in all_b)
    uy2 = max(b[3] for b in all_b)
    if not rider_bboxes:
        bh = max(1.0, uy2 - uy1)
        uy1 -= bh * 0.55
    uw = max(1.0, ux2 - ux1)
    uh = max(1.0, uy2 - uy1)
    return (
        max(0, int(round(ux1 - uw * pad_ratio))),
        max(0, int(round(uy1 - uh * pad_ratio))),
        min(w_img, int(round(ux2 + uw * pad_ratio))),
        min(h_img, int(round(uy2 + uh * pad_ratio))),
    )


def save_event_evidence(
    event: ConfirmedViolationEvent,
    plate_reading: PlateReading,
    camera_id: str,
    cfg: dict[str, Any] | None = None,
    video_clip_path: str | None = None,
) -> SavedEvidence:
    """Save original vehicle+rider crop, annotated image, plate crop, and JSON record."""
    config = cfg or load_config()
    ensure_directories(config)
    paths = config.get("paths", {})
    ev_cfg = config.get("evidence", {})

    img_dir = resolve_path(paths.get("evidence_images_dir", "data/evidence/images"))
    plate_dir = resolve_path(paths.get("evidence_plates_dir", "data/evidence/plates"))
    rec_dir = resolve_path(paths.get("evidence_records_dir", "data/evidence/records"))

    snap = event.best_snapshot
    frame = snap.frame

    # 1. Original vehicle + rider crop
    orig_path_str: str | None = None
    if ev_cfg.get("save_original_frame", True):
        cx1, cy1, cx2, cy2 = _compute_union_crop_box(snap.bike_bbox, snap.rider_bboxes, frame.shape, pad_ratio=0.15)
        orig_crop = frame[cy1:cy2, cx1:cx2]
        orig_path = img_dir / f"{event.event_id}_orig.jpg"
        cv2.imwrite(str(orig_path), orig_crop)
        orig_path_str = str(orig_path)

    # 2. Annotated full-frame / context image with bbox, label, timestamp, camera ID, track ID, confidence
    annot_path_str: str | None = None
    if ev_cfg.get("save_annotated_image", True):
        annot = frame.copy()
        bx1, by1, bx2, by2 = [int(round(v)) for v in snap.bike_bbox]
        cv2.rectangle(annot, (bx1, by1), (bx2, by2), (0, 60, 255), 3)
        for rx1, ry1, rx2, ry2 in snap.rider_bboxes:
            cv2.rectangle(annot, (int(round(rx1)), int(round(ry1))), (int(round(rx2)), int(round(ry2))), (255, 200, 50), 2)
        if (
            plate_reading.plate_bbox_frame is not None
            and plate_reading.source_frame_index == snap.frame_index
        ):
            px1, py1, px2, py2 = plate_reading.plate_bbox_frame
            cv2.rectangle(annot, (px1, py1), (px2, py2), (0, 255, 180), 2)

        lbl = f"{event.track_id} | {event.violation_type} ({event.confidence:.2f}) | Riders:{event.rider_count}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty1 = max(0, by1 - th - 10)
        cv2.rectangle(annot, (bx1, ty1), (bx1 + tw + 10, ty1 + th + 10), (0, 60, 255), -1)
        cv2.putText(annot, lbl, (bx1 + 5, ty1 + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

        vtime = format_video_timestamp(event.video_timestamp_sec)
        wtime = event.wall_timestamp.strftime("%Y-%m-%d %H:%M:%S")
        header = f"EV:{event.event_id} | CAM:{camera_id} | {vtime} | {wtime} | PLATE:{plate_reading.registration_number}"
        cv2.rectangle(annot, (0, 0), (annot.shape[1], 32), (18, 18, 18), -1)
        cv2.putText(annot, header, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

        annot_path = img_dir / f"{event.event_id}_annot.jpg"
        cv2.imwrite(str(annot_path), annot)
        annot_path_str = str(annot_path)

    # 3. Plate crop
    plate_path_str: str | None = None
    if ev_cfg.get("save_plate_crop", True) and plate_reading.plate_crop is not None and plate_reading.plate_crop.size > 0:
        plate_path = plate_dir / f"{event.event_id}_plate.jpg"
        cv2.imwrite(str(plate_path), plate_reading.plate_crop)
        plate_path_str = str(plate_path)

    # 4. JSON evidence record (matching exact AGENTS.md schema)
    record = {
        "event_id": event.event_id,
        "vehicle_id": event.track_id,
        "vehicle_type": event.vehicle_type,
        "violation_type": event.violation_type,
        "registration_number": plate_reading.registration_number,
        "raw_ocr_text": plate_reading.raw_ocr_text,
        "ocr_confidence": round(plate_reading.ocr_confidence, 4),
        "timestamp": event.wall_timestamp.isoformat(),
        "video_timestamp": format_video_timestamp(event.video_timestamp_sec),
        "camera_id": camera_id,
        "confidence": round(event.confidence, 4),
        "rider_count": event.rider_count,
        "evidence_image": annot_path_str or orig_path_str,
        "evidence_original_crop": orig_path_str,
        "evidence_plate_crop": plate_path_str,
        "evidence_video": video_clip_path,
        "verification_status": "Pending Review",
    }
    json_path = rec_dir / f"{event.event_id}.json"
    json_str = json.dumps(record, indent=2)
    json_path.write_text(json_str, encoding="utf-8")

    return SavedEvidence(
        original_image_path=orig_path_str,
        annotated_image_path=annot_path_str,
        plate_crop_path=plate_path_str,
        video_clip_path=video_clip_path,
        json_record_path=str(json_path),
        sharpness_score=float(snap.clarity_score),
        metadata_json=json_str,
    )


def cleanup_expired_evidence(retention_days: int | None = None, cfg: dict[str, Any] | None = None) -> int:
    """Delete evidence files older than retention_days (Privacy & Security requirement)."""
    config = cfg or load_config()
    days = int(retention_days if retention_days is not None else config.get("privacy", {}).get("retention_days", 30))
    cutoff = time.time() - (max(0, days) * 86400)
    paths = config.get("paths", {})
    deleted = 0
    for key in (
        "evidence_images_dir",
        "evidence_clips_dir",
        "evidence_plates_dir",
        "evidence_records_dir",
    ):
        d = resolve_path(paths.get(key, ""))
        if not d.exists():
            continue
        for f in d.iterdir():
            if f.is_file() and f.name != ".gitkeep" and f.stat().st_mtime < cutoff:
                f.unlink(missing_ok=True)
                deleted += 1
    return deleted
