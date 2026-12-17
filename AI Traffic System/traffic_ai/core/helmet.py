"""Pre-trained helmet detection module with tightened head-count fusion and unknown-safe rules."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

from core.config import load_config, resolve_device, resolve_path
from core.rider_association import BikeAssociation


@dataclass(slots=True)
class HelmetDetection:
    """Single helmet / no-helmet detection mapped back to frame coordinates."""

    label: str  # "helmet" | "no_helmet"
    raw_class_name: str
    confidence: float
    bbox_frame: tuple[float, float, float, float]
    crop_source: str  # "head_crop" | "bike_rider_crop"


@dataclass(slots=True)
class RiderHelmetResult:
    """Per-rider helmet classification result linked to a motorcycle track."""

    person_id: str
    bike_id: str
    head_crop_box: tuple[int, int, int, int]
    head_crop_size: tuple[int, int]  # (width, height)
    skipped_tiny: bool
    status: str  # "helmet" | "no_helmet" | "unknown" | "skipped_tiny"
    confidence: float
    method: str


@dataclass(slots=True)
class BikeHelmetEvaluation:
    """Combined per-motorcycle helmet evaluation from head crops and tightened bike+rider crop."""

    bike_id: str
    head_crop_results: list[RiderHelmetResult]
    bike_crop_rider_results: list[RiderHelmetResult]
    bike_crop_detections: list[HelmetDetection]
    filtered_head_detections: list[HelmetDetection]
    bike_crop_box: tuple[int, int, int, int]
    bike_crop_skipped_tiny: bool
    person_based_count: int
    head_based_count: int
    fused_raw_count: int


def _normalize_helmet_class(raw_name: str) -> str | None:
    norm = " ".join(raw_name.strip().lower().replace("_", " ").replace("-", " ").split())
    if "without" in norm or norm.startswith("no ") or "no helmet" in norm:
        return "no_helmet"
    if "helmet" in norm or "with" in norm:
        return "helmet"
    return None


def is_confident_no_helmet(result: RiderHelmetResult, min_conf: float) -> bool:
    """Hard rule: only confident 'no_helmet' counts as a violation signal; 'unknown' never does."""
    if result.skipped_tiny:
        return False
    if result.status != "no_helmet":
        return False
    return float(result.confidence) >= float(min_conf)


def count_confident_no_helmet_in_window(
    observations: list[tuple[str, float]],
    min_conf: float,
    window_m: int,
) -> tuple[int, float]:
    """Count confident 'no_helmet' hits in the last M observations.

    'unknown', 'helmet', and 'skipped_tiny' frames NEVER count as positive hits toward the window.
    Returns (positive_count, mean_positive_confidence).
    """
    recent = observations[-max(1, int(window_m)) :]
    pos_confs = [
        float(conf)
        for status, conf in recent
        if status == "no_helmet" and float(conf) >= float(min_conf)
    ]
    if not pos_confs:
        return 0, 0.0
    return len(pos_confs), sum(pos_confs) / len(pos_confs)


def compute_head_box(
    person_bbox: tuple[float, float, float, float],
    frame_shape: tuple[int, ...],
    head_top_ratio: float = 0.45,
    padding_ratio: float = 0.15,
) -> tuple[int, int, int, int]:
    """Extract upper head region of a person box with configurable padding, clamped to frame."""
    h_img, w_img = frame_shape[:2]
    px1, py1, px2, py2 = person_bbox
    pw = max(1.0, px2 - px1)
    ph = max(1.0, py2 - py1)

    hy2 = py1 + ph * head_top_ratio
    hh = max(1.0, hy2 - py1)
    pad_x = pw * padding_ratio
    pad_y = hh * padding_ratio

    x1 = max(0, int(round(px1 - pad_x)))
    y1 = max(0, int(round(py1 - pad_y)))
    x2 = min(w_img, int(round(px2 + pad_x)))
    y2 = min(h_img, int(round(hy2 + pad_y)))
    return x1, y1, max(x1, x2), max(y1, y2)


def compute_bike_rider_box(
    bike_bbox: tuple[float, float, float, float],
    rider_bboxes: list[tuple[float, float, float, float]],
    frame_shape: tuple[int, ...],
    padding_ratio: float = 0.08,
) -> tuple[int, int, int, int]:
    """Compute union bounding box of a motorcycle and its bound riders with minimal padding."""
    h_img, w_img = frame_shape[:2]
    all_boxes = [bike_bbox, *rider_bboxes]
    ux1 = min(b[0] for b in all_boxes)
    uy1 = min(b[1] for b in all_boxes)
    ux2 = max(b[2] for b in all_boxes)
    uy2 = max(b[3] for b in all_boxes)

    if not rider_bboxes:
        bh = max(1.0, uy2 - uy1)
        uy1 = uy1 - bh * 0.55

    uw = max(1.0, ux2 - ux1)
    uh = max(1.0, uy2 - uy1)
    pad_x = uw * padding_ratio
    pad_y = uh * padding_ratio

    x1 = max(0, int(round(ux1 - pad_x)))
    y1 = max(0, int(round(uy1 - pad_y)))
    x2 = min(w_img, int(round(ux2 + pad_x)))
    y2 = min(h_img, int(round(uy2 + pad_y)))
    return x1, y1, max(x1, x2), max(y1, y2)


def _point_in_tight_rider_upper(
    cx: float,
    cy: float,
    person_bbox: tuple[float, float, float, float],
) -> bool:
    px1, py1, px2, py2 = person_bbox
    ph = max(1.0, py2 - py1)
    return px1 <= cx <= px2 and (py1 - 0.05 * ph) <= cy <= (py1 + 0.55 * ph)


def _point_in_other_bike_region(
    cx: float,
    cy: float,
    other_bike_bbox: tuple[float, float, float, float],
) -> bool:
    ox1, oy1, ox2, oy2 = other_bike_bbox
    oh = max(1.0, oy2 - oy1)
    return ox1 <= cx <= ox2 and (oy1 - 0.65 * oh) <= cy <= oy2


def filter_head_detections_for_bike(
    detections: list[HelmetDetection],
    bike_bbox: tuple[float, float, float, float],
    rider_bboxes: list[tuple[float, float, float, float]],
    other_bike_boxes: list[tuple[float, float, float, float]] | None = None,
) -> list[HelmetDetection]:
    """Tighten head_based_count: keep only heads horizontally in bike_bbox, not in other bikes,
    and inside tight bound-rider upper boxes (or unpadded bike upper zone when person_count == 0).
    """
    bx1, by1, bx2, by2 = bike_bbox
    bh = max(1.0, by2 - by1)
    others = other_bike_boxes or []

    kept: list[HelmetDetection] = []
    for det in detections:
        dcx = 0.5 * (det.bbox_frame[0] + det.bbox_frame[2])
        dcy = 0.5 * (det.bbox_frame[1] + det.bbox_frame[3])

        # Horizontally within this bike's own bounding box
        if not (bx1 <= dcx <= bx2):
            continue

        # Must not belong to another motorcycle's region
        if any(_point_in_other_bike_region(dcx, dcy, ob) for ob in others):
            continue

        if rider_bboxes:
            if not any(_point_in_tight_rider_upper(dcx, dcy, rb) for rb in rider_bboxes):
                continue
        else:
            # person_count == 0 -> unpadded bike upper zone
            if not ((by1 - 0.60 * bh) <= dcy <= (by1 + 0.35 * bh)):
                continue

        kept.append(det)
    return kept


class HelmetDetector:
    """Runs pre-trained local YOLO helmet/no-helmet detector on rider crops."""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        weights_filename_override: str | None = None,
        repo_id_override: str | None = None,
        conf_override: float | None = None,
    ) -> None:
        self.cfg = cfg or load_config()
        models_cfg = self.cfg.get("models", {})
        h_cfg = models_cfg.get("helmet", {})

        self.device = resolve_device(models_cfg.get("device", "auto"))
        self.conf_threshold = float(conf_override if conf_override is not None else h_cfg.get("conf_threshold", 0.35))
        self.head_top_ratio = float(h_cfg.get("head_top_ratio", 0.45))
        self.crop_padding_ratio = float(h_cfg.get("crop_padding_ratio", 0.15))
        self.min_crop_size_px = int(h_cfg.get("min_crop_size_px", 24))
        self.upscale_target_px = int(h_cfg.get("upscale_target_px", 224))

        cache_dir = resolve_path(models_cfg.get("cache_dir", "models"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        filename = str(weights_filename_override or h_cfg.get("filename", "yolov11s(80 epochs).pt"))
        local_weights = cache_dir / filename
        if not local_weights.exists():
            repo_id = str(repo_id_override or h_cfg.get("repo_id", "nnsohamnn/helmet-detection-yolo11"))
            downloaded = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(cache_dir))
            local_weights = Path(downloaded)

        self.model = YOLO(str(local_weights))
        self.names: dict[int, str] = {int(k): str(v) for k, v in self.model.names.items()}
        self.class_map: dict[int, str] = {}
        for cid, cname in self.names.items():
            norm = _normalize_helmet_class(cname)
            if norm is not None:
                self.class_map[cid] = norm

    def is_crop_tiny(self, x1: int, y1: int, x2: int, y2: int) -> bool:
        """Return True if crop width or height is below min_crop_size_px."""
        return (x2 - x1) < self.min_crop_size_px or (y2 - y1) < self.min_crop_size_px

    def detect_on_crop(
        self,
        frame: np.ndarray,
        crop_box: tuple[int, int, int, int],
        crop_source: str,
    ) -> tuple[list[HelmetDetection], bool]:
        """Run helmet detector on a sub-crop (upscaling small crops). Returns (detections, skipped_tiny)."""
        x1, y1, x2, y2 = crop_box
        if self.is_crop_tiny(x1, y1, x2, y2):
            return [], True

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return [], True

        ch, cw = crop.shape[:2]
        scale = 1.0
        if max(ch, cw) < self.upscale_target_px:
            scale = min(4.0, float(self.upscale_target_px) / float(max(ch, cw)))
            inp = cv2.resize(
                crop,
                (max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))),
                interpolation=cv2.INTER_CUBIC,
            )
        else:
            inp = crop

        results = self.model.predict(
            source=inp,
            conf=self.conf_threshold,
            device=self.device,
            verbose=False,
        )
        dets: list[HelmetDetection] = []
        if not results or results[0].boxes is None:
            return dets, False

        boxes = results[0].boxes
        for xyxy, cls_val, conf_val in zip(
            boxes.xyxy.cpu().tolist(),
            boxes.cls.cpu().tolist(),
            boxes.conf.cpu().tolist(),
        ):
            cid = int(cls_val)
            label = self.class_map.get(cid)
            if label is None:
                continue
            bx1 = x1 + float(xyxy[0]) / scale
            by1 = y1 + float(xyxy[1]) / scale
            bx2 = x1 + float(xyxy[2]) / scale
            by2 = y1 + float(xyxy[3]) / scale
            dets.append(
                HelmetDetection(
                    label=label,
                    raw_class_name=self.names.get(cid, str(cid)),
                    confidence=float(conf_val),
                    bbox_frame=(bx1, by1, bx2, by2),
                    crop_source=crop_source,
                )
            )
        return dets, False

    def evaluate_bike(
        self,
        frame: np.ndarray,
        bike_assoc: BikeAssociation,
        other_bike_boxes: list[tuple[float, float, float, float]] | None = None,
    ) -> BikeHelmetEvaluation:
        """Evaluate both head crops of bound riders and tightened whole bike+rider crop."""
        bike_id = bike_assoc.bike.prefixed_id
        head_crop_results: list[RiderHelmetResult] = []
        rider_boxes = [rb.person.bbox for rb in bike_assoc.riders]

        # 1. Per-rider head crop evaluation
        for rb in bike_assoc.riders:
            hbox = compute_head_box(
                rb.person.bbox,
                frame.shape,
                head_top_ratio=self.head_top_ratio,
                padding_ratio=self.crop_padding_ratio,
            )
            cw = hbox[2] - hbox[0]
            ch = hbox[3] - hbox[1]
            dets, skipped = self.detect_on_crop(frame, hbox, crop_source="head_crop")
            if skipped:
                head_crop_results.append(
                    RiderHelmetResult(
                        person_id=rb.person.prefixed_id,
                        bike_id=bike_id,
                        head_crop_box=hbox,
                        head_crop_size=(cw, ch),
                        skipped_tiny=True,
                        status="skipped_tiny",
                        confidence=0.0,
                        method="head_crop",
                    )
                )
            elif not dets:
                head_crop_results.append(
                    RiderHelmetResult(
                        person_id=rb.person.prefixed_id,
                        bike_id=bike_id,
                        head_crop_box=hbox,
                        head_crop_size=(cw, ch),
                        skipped_tiny=False,
                        status="unknown",
                        confidence=0.0,
                        method="head_crop",
                    )
                )
            else:
                best = max(dets, key=lambda d: d.confidence)
                head_crop_results.append(
                    RiderHelmetResult(
                        person_id=rb.person.prefixed_id,
                        bike_id=bike_id,
                        head_crop_box=hbox,
                        head_crop_size=(cw, ch),
                        skipped_tiny=False,
                        status=best.label,
                        confidence=best.confidence,
                        method="head_crop",
                    )
                )

        # 2. Whole motorcycle + rider crop evaluation with tightened head_based_count
        bike_crop_box = compute_bike_rider_box(
            bike_assoc.bike.bbox,
            rider_boxes,
            frame.shape,
            padding_ratio=0.08,
        )
        bike_dets, bike_skipped = self.detect_on_crop(frame, bike_crop_box, crop_source="bike_rider_crop")
        filtered_heads = filter_head_detections_for_bike(
            bike_dets,
            bike_bbox=bike_assoc.bike.bbox,
            rider_bboxes=rider_boxes,
            other_bike_boxes=other_bike_boxes,
        )

        # Match filtered detections back to each bound rider's head box
        bike_crop_rider_results: list[RiderHelmetResult] = []
        for rb in bike_assoc.riders:
            hbox = compute_head_box(
                rb.person.bbox,
                frame.shape,
                head_top_ratio=self.head_top_ratio,
                padding_ratio=self.crop_padding_ratio,
            )
            cw = hbox[2] - hbox[0]
            ch = hbox[3] - hbox[1]
            hcx = 0.5 * (hbox[0] + hbox[2])
            hcy = 0.5 * (hbox[1] + hbox[3])

            matching = [
                d
                for d in filtered_heads
                if _point_in_tight_rider_upper(
                    0.5 * (d.bbox_frame[0] + d.bbox_frame[2]),
                    0.5 * (d.bbox_frame[1] + d.bbox_frame[3]),
                    rb.person.bbox,
                )
            ]
            if matching:
                best = min(
                    matching,
                    key=lambda d: (
                        (0.5 * (d.bbox_frame[0] + d.bbox_frame[2]) - hcx) ** 2
                        + (0.5 * (d.bbox_frame[1] + d.bbox_frame[3]) - hcy) ** 2
                    )
                    - d.confidence * 100.0,
                )
                status = best.label
                conf = best.confidence
            else:
                status = "unknown"
                conf = 0.0

            bike_crop_rider_results.append(
                RiderHelmetResult(
                    person_id=rb.person.prefixed_id,
                    bike_id=bike_id,
                    head_crop_box=hbox,
                    head_crop_size=(cw, ch),
                    skipped_tiny=False,
                    status=status,
                    confidence=conf,
                    method="bike_rider_crop",
                )
            )

        person_based_count = bike_assoc.raw_rider_count
        head_based_count = len(filtered_heads)
        fused_raw_count = max(person_based_count, head_based_count)

        return BikeHelmetEvaluation(
            bike_id=bike_id,
            head_crop_results=head_crop_results,
            bike_crop_rider_results=bike_crop_rider_results,
            bike_crop_detections=bike_dets,
            filtered_head_detections=filtered_heads,
            bike_crop_box=bike_crop_box,
            bike_crop_skipped_tiny=bike_skipped,
            person_based_count=person_based_count,
            head_based_count=head_based_count,
            fused_raw_count=fused_raw_count,
        )
