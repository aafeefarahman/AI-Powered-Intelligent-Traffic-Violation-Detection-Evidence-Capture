"""Pre-trained YOLO vehicle and person detector with ByteTrack integration."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

from core.config import load_config, resolve_device, resolve_path


@dataclass(slots=True)
class Detection:
    """Single tracked or untracked detection from YOLO."""

    track_id: int | None
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in frame coordinates


class VehicleDetector:
    """Loads pre-trained COCO YOLO weights and runs ByteTrack on configured traffic classes."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or load_config()
        models_cfg = self.cfg.get("models", {})
        veh_cfg = models_cfg.get("vehicle", {})
        trk_cfg = self.cfg.get("tracking", {})

        self.device = resolve_device(models_cfg.get("device", "auto"))
        self.conf_threshold = float(veh_cfg.get("conf_threshold", 0.35))
        self.iou_threshold = float(veh_cfg.get("iou_threshold", 0.45))
        self.imgsz = int(veh_cfg.get("imgsz", 640))
        self.tracker_config = str(trk_cfg.get("tracker_config", "bytetrack.yaml"))

        cache_dir = resolve_path(models_cfg.get("cache_dir", "models"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        weights_name = str(veh_cfg.get("weights", "yolo11n.pt"))
        weights_path = Path(weights_name)
        if not weights_path.is_absolute():
            weights_path = cache_dir / weights_name

        self.model = YOLO(str(weights_path))
        self.names: dict[int, str] = {int(k): str(v) for k, v in self.model.names.items()}

        wanted = {str(c).strip().lower() for c in veh_cfg.get("target_classes", [])}
        self.target_class_ids: list[int] = [
            cid for cid, cname in self.names.items() if cname.strip().lower() in wanted
        ]
        if not self.target_class_ids:
            raise RuntimeError(f"None of target_classes {sorted(wanted)} found in model.names={self.names}")

    def reset_tracker(self) -> None:
        """Reset Ultralytics predictor state between videos so track IDs start fresh."""
        self.model.predictor = None

    @staticmethod
    def resize_frame(frame: np.ndarray, max_long_side: int) -> np.ndarray:
        """Resize frame proportionally if its long side exceeds max_long_side."""
        if max_long_side <= 0:
            return frame
        h, w = frame.shape[:2]
        long_side = max(h, w)
        if long_side <= max_long_side:
            return frame
        scale = float(max_long_side) / float(long_side)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    def track_frame(self, frame: np.ndarray) -> tuple[list[Detection], float]:
        """Run YOLO + ByteTrack on a single frame. Returns (detections, inference_seconds)."""
        t0 = time.perf_counter()
        results = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_config,
            classes=self.target_class_ids,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        elapsed = time.perf_counter() - t0

        detections: list[Detection] = []
        if not results or results[0].boxes is None:
            return detections, elapsed

        boxes = results[0].boxes
        xyxy_list = boxes.xyxy.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        id_list = boxes.id.cpu().tolist() if boxes.id is not None else [None] * len(xyxy_list)

        for xyxy, cls_val, conf_val, raw_id in zip(xyxy_list, cls_list, conf_list, id_list):
            cid = int(cls_val)
            cname = self.names.get(cid, str(cid))
            tid = int(raw_id) if raw_id is not None else None
            detections.append(
                Detection(
                    track_id=tid,
                    class_id=cid,
                    class_name=cname,
                    confidence=float(conf_val),
                    bbox=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                )
            )
        return detections, elapsed
