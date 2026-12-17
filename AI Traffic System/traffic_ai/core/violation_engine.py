"""Violation engine: N-of-M temporal validation, cooldown/spatial/plate dedupe, and best-frame tracking."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import cv2
import numpy as np

from core.config import seconds_to_processed_frames
from core.helmet import (
    BikeHelmetEvaluation,
    RiderHelmetResult,
    is_confident_no_helmet,
)
from core.rider_association import BikeAssociation, is_triple_riding


def compute_sharpness(crop: np.ndarray) -> float:
    """Estimate image sharpness using variance of Laplacian."""
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / max(1e-6, area_a + area_b - inter)


@dataclass(slots=True)
class BestFrameSnapshot:
    """Clearest captured frame & vehicle region for a confirmed violation."""

    frame_index: int
    video_sec: float
    wall_ts: datetime
    frame: np.ndarray
    bike_bbox: tuple[float, float, float, float]
    rider_bboxes: list[tuple[float, float, float, float]]
    confidence: float
    rider_count: int
    clarity_score: float
    helmet_label: str


@dataclass
class ConfirmedViolationEvent:
    """Confirmed, deduplicated violation event ready for plate OCR & evidence capture."""

    event_id: str
    track_id: str
    vehicle_type: str
    violation_type: str
    confidence: float
    rider_count: int
    video_timestamp_sec: float
    wall_timestamp: datetime
    frame_index: int
    best_snapshot: BestFrameSnapshot
    candidate_snapshots: list[BestFrameSnapshot] = field(default_factory=list)


@dataclass(slots=True)
class _ActiveIncident:
    event_id: str
    track_id: str
    violation_type: str
    last_seen_sec: float
    last_bbox: tuple[float, float, float, float]
    plate_text: str | None = None


class ViolationEngine:
    """Evaluates No Helmet and Triple Riding with temporal validation and deduplication."""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        fps: float = 30.0,
        stride: int = 3,
        run_id: str = "RUN",
    ) -> None:
        v_cfg = (cfg or {}).get("violations", {})
        h_cfg = (cfg or {}).get("models", {}).get("helmet", {})

        self.fps = float(fps)
        self.stride = max(1, int(stride))
        self.run_id = run_id

        win_sec = float(v_cfg.get("temporal_window_seconds", 0.8))
        cfg_n = int(v_cfg.get("temporal_n", 5))
        cfg_m = int(v_cfg.get("temporal_m", 8))
        self.window_m = seconds_to_processed_frames(win_sec, fps=self.fps, stride=self.stride, minimum=5)
        ratio = float(cfg_n) / float(max(1, cfg_m))
        self.required_n = max(2, min(self.window_m, int(round(self.window_m * ratio))))

        self.min_avg_conf = float(v_cfg.get("min_avg_confidence", 0.40))
        self.helmet_min_conf = float(h_cfg.get("conf_threshold", 0.35))
        self.cooldown_seconds = float(v_cfg.get("cooldown_seconds", 15.0))
        self.spatial_iou_thresh = float(v_cfg.get("spatial_dedupe_iou_threshold", 0.35))
        self.triple_threshold = int(v_cfg.get("triple_riding_threshold", 2))

        # Per-(track_id, violation_type) sliding window of (is_positive: bool, confidence: float)
        self._windows: dict[tuple[str, str], deque[tuple[bool, float]]] = defaultdict(
            lambda: deque(maxlen=self.window_m)
        )
        # Recent candidate snapshots per track for clearest-frame & multi-frame OCR selection
        self._track_snapshots: dict[str, list[BestFrameSnapshot]] = defaultdict(list)
        # Deduplication state
        self._recent_incidents: list[_ActiveIncident] = []
        self._event_seq = 0
        self.suppressed_by_temporal = 0
        self.suppressed_by_dedupe = 0

    def _next_event_id(self) -> str:
        self._event_seq += 1
        return f"EVT_{self.run_id}_{self._event_seq:04d}"

    def _extract_no_helmet_signal(
        self,
        helmet_eval: BikeHelmetEvaluation,
    ) -> tuple[bool, float]:
        """Return (is_confident_no_helmet, max_conf). Hard rule: 'unknown' NEVER counts as True."""
        best_conf = 0.0
        for res in helmet_eval.head_crop_results:
            if is_confident_no_helmet(res, self.helmet_min_conf):
                best_conf = max(best_conf, res.confidence)
        for res in helmet_eval.bike_crop_rider_results:
            if is_confident_no_helmet(res, self.helmet_min_conf):
                best_conf = max(best_conf, res.confidence)
        for det in helmet_eval.filtered_head_detections:
            if det.label == "no_helmet" and det.confidence >= self.helmet_min_conf:
                best_conf = max(best_conf, det.confidence)
        return (best_conf > 0.0), best_conf

    def _make_snapshot(
        self,
        frame: np.ndarray,
        frame_idx: int,
        video_sec: float,
        wall_ts: datetime,
        bike_assoc: BikeAssociation,
        confidence: float,
        helmet_label: str,
    ) -> BestFrameSnapshot:
        bx1, by1, bx2, by2 = bike_assoc.bike.bbox
        rider_boxes = [rb.person.bbox for rb in bike_assoc.riders]
        all_boxes = [bike_assoc.bike.bbox, *rider_boxes]
        ux1 = max(0, int(round(min(b[0] for b in all_boxes))))
        uy1 = max(0, int(round(min(b[1] for b in all_boxes))))
        ux2 = min(frame.shape[1], int(round(max(b[2] for b in all_boxes))))
        uy2 = min(frame.shape[0], int(round(max(b[3] for b in all_boxes))))
        crop = frame[uy1:uy2, ux1:ux2]
        area = float(max(1, (ux2 - ux1) * (uy2 - uy1)))
        sharp = compute_sharpness(crop)
        clarity = sharp * (area ** 0.5) * max(0.1, confidence)

        snap = BestFrameSnapshot(
            frame_index=frame_idx,
            video_sec=video_sec,
            wall_ts=wall_ts,
            frame=frame.copy(),
            bike_bbox=bike_assoc.bike.bbox,
            rider_bboxes=rider_boxes,
            confidence=confidence,
            rider_count=bike_assoc.smoothed_rider_count,
            clarity_score=clarity,
            helmet_label=helmet_label,
        )
        return snap

    def _is_deduped(
        self,
        track_id: str,
        violation_type: str,
        video_sec: float,
        bike_bbox: tuple[float, float, float, float],
    ) -> bool:
        for inc in self._recent_incidents:
            if inc.violation_type != violation_type:
                continue
            if (video_sec - inc.last_seen_sec) > self.cooldown_seconds:
                continue
            # Same track within cooldown
            if inc.track_id == track_id:
                inc.last_seen_sec = video_sec
                inc.last_bbox = bike_bbox
                return True
            # Spatial overlap fallback for ID switches
            if bbox_iou(inc.last_bbox, bike_bbox) >= self.spatial_iou_thresh:
                inc.last_seen_sec = video_sec
                inc.last_bbox = bike_bbox
                return True
        return False

    def get_track_snapshots(self, track_id: str) -> list[BestFrameSnapshot]:
        """Return captured snapshots for a track sorted by clarity descending."""
        return sorted(self._track_snapshots.get(track_id, []), key=lambda s: s.clarity_score, reverse=True)

    def update(
        self,
        frame: np.ndarray,
        frame_idx: int,
        video_sec: float,
        wall_ts: datetime,
        bike_assoc: BikeAssociation,
        helmet_eval: BikeHelmetEvaluation,
    ) -> list[ConfirmedViolationEvent]:
        """Evaluate one motorcycle track on the current frame and return newly confirmed violations."""
        track_id = bike_assoc.bike.prefixed_id
        no_helmet_hit, no_helmet_conf = self._extract_no_helmet_signal(helmet_eval)
        triple_hit = is_triple_riding(bike_assoc.smoothed_rider_count, threshold=self.triple_threshold)
        triple_conf = bike_assoc.bike.confidence if triple_hit else 0.0

        # Summarize helmet status string for display
        statuses = [r.status for r in helmet_eval.head_crop_results if r.status not in ("unknown", "skipped_tiny")]
        if not statuses:
            statuses = [d.label for d in helmet_eval.filtered_head_detections]
        if "no_helmet" in statuses:
            h_lbl = "Without Helmet"
        elif "helmet" in statuses:
            h_lbl = "With Helmet"
        else:
            h_lbl = "Unknown"

        # Save bounded snapshot buffer per track for clearest-frame & plate OCR selection
        snap_conf = max(no_helmet_conf, bike_assoc.bike.confidence)
        snap = self._make_snapshot(frame, frame_idx, video_sec, wall_ts, bike_assoc, snap_conf, h_lbl)
        snaps = self._track_snapshots[track_id]
        snaps.append(snap)
        if len(snaps) > 12:
            # Keep the 12 clearest snapshots for this track
            snaps.sort(key=lambda s: s.clarity_score, reverse=True)
            del snaps[12:]

        confirmed: list[ConfirmedViolationEvent] = []
        checks = [
            ("No Helmet", no_helmet_hit, no_helmet_conf),
            ("Triple Riding", triple_hit, triple_conf),
        ]

        for v_type, is_hit, conf in checks:
            win = self._windows[(track_id, v_type)]
            win.append((bool(is_hit), float(conf)))

            pos_confs = [c for hit, c in win if hit]
            pos_count = len(pos_confs)
            if pos_count == 0:
                continue

            mean_conf = sum(pos_confs) / pos_count
            if pos_count < self.required_n or mean_conf < self.min_avg_conf:
                if is_hit:
                    self.suppressed_by_temporal += 1
                continue

            if self._is_deduped(track_id, v_type, video_sec, bike_assoc.bike.bbox):
                self.suppressed_by_dedupe += 1
                continue

            event_id = self._next_event_id()
            self._recent_incidents.append(
                _ActiveIncident(
                    event_id=event_id,
                    track_id=track_id,
                    violation_type=v_type,
                    last_seen_sec=video_sec,
                    last_bbox=bike_assoc.bike.bbox,
                )
            )
            ranked = self.get_track_snapshots(track_id)
            best = ranked[0] if ranked else snap
            confirmed.append(
                ConfirmedViolationEvent(
                    event_id=event_id,
                    track_id=track_id,
                    vehicle_type=bike_assoc.bike.class_name,
                    violation_type=v_type,
                    confidence=mean_conf,
                    rider_count=bike_assoc.smoothed_rider_count,
                    video_timestamp_sec=best.video_sec,
                    wall_timestamp=best.wall_ts,
                    frame_index=best.frame_index,
                    best_snapshot=best,
                    candidate_snapshots=ranked[:5],
                )
            )

        return confirmed
