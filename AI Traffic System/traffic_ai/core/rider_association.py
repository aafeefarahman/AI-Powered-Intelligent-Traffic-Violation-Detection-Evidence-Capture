"""Geometric rider-to-motorcycle association and mode-smoothed rider counting."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from core.config import seconds_to_processed_frames
from core.tracker import TrackedObject

PALETTE: list[tuple[int, int, int]] = [
    (0, 165, 255),   # Orange
    (255, 80, 180),  # Magenta
    (60, 230, 80),   # Green
    (255, 220, 40),  # Cyan-yellow
    (180, 110, 255), # Violet
    (60, 180, 255),  # Amber
    (255, 130, 60),  # Sky blue
    (120, 255, 180), # Mint
]


@dataclass(slots=True)
class RiderBinding:
    """Binding of a tracked person to a tracked motorcycle in a single frame."""

    person: TrackedObject
    bike_id: str
    iop: float
    iou: float
    score: float


@dataclass(slots=True)
class BikeAssociation:
    """Per-motorcycle association result for the current processed frame."""

    bike: TrackedObject
    riders: list[RiderBinding]
    raw_rider_count: int
    smoothed_rider_count: int


@dataclass(slots=True)
class FrameAssociationResult:
    """Complete rider-to-bike mapping for a frame."""

    bike_associations: dict[str, BikeAssociation]
    person_to_bike: dict[str, RiderBinding]
    unbound_persons: list[TrackedObject]


def _box_iou_and_iop(
    person_box: tuple[float, float, float, float],
    bike_box: tuple[float, float, float, float],
) -> tuple[float, float]:
    px1, py1, px2, py2 = person_box
    bx1, by1, bx2, by2 = bike_box

    ix1 = max(px1, bx1)
    iy1 = max(py1, by1)
    ix2 = min(px2, bx2)
    iy2 = min(py2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

    p_area = max(1e-6, (px2 - px1) * (py2 - py1))
    b_area = max(1e-6, (bx2 - bx1) * (by2 - by1))
    union = max(1e-6, p_area + b_area - inter)
    return inter / union, inter / p_area


def _recent_mode(values: deque[int]) -> int:
    """Return the statistical mode of values; break ties by most recent value."""
    if not values:
        return 0
    counts = Counter(values)
    max_freq = max(counts.values())
    tied = {v for v, c in counts.items() if c == max_freq}
    for v in reversed(values):
        if v in tied:
            return v
    return values[-1]


class RiderAssociator:
    """Associates tracked persons to motorcycles using configurable geometric rules and mode smoothing."""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        fps: float = 30.0,
        stride: int = 1,
    ) -> None:
        ra_cfg = (cfg or {}).get("rider_association", {})
        self.min_iop = float(ra_cfg.get("min_iop_threshold", 0.18))
        self.expand_x = float(ra_cfg.get("bike_expand_x", 0.25))
        self.expand_y_top = float(ra_cfg.get("bike_expand_y_top", 0.45))
        self.expand_y_bottom = float(ra_cfg.get("bike_expand_y_bottom", 0.15))
        self.max_person_top_ratio = float(ra_cfg.get("max_person_top_ratio", 0.65))
        self.max_person_center_y_ratio = float(ra_cfg.get("max_person_center_y_ratio", 0.85))

        win_sec = float(ra_cfg.get("rider_count_window_seconds", 0.8))
        min_frames = int(ra_cfg.get("min_rider_count_window_frames", 5))
        self.window_frames = seconds_to_processed_frames(win_sec, fps=fps, stride=stride, minimum=min_frames)
        self._count_history: dict[str, deque[int]] = defaultdict(lambda: deque(maxlen=self.window_frames))

    def _evaluate_pair(
        self,
        person: TrackedObject,
        bike: TrackedObject,
    ) -> tuple[bool, float, float, float]:
        px1, py1, px2, py2 = person.bbox
        bx1, by1, bx2, by2 = bike.bbox
        bw = max(1.0, bx2 - bx1)
        bh = max(1.0, by2 - by1)

        # 1. Intersection area / person area >= threshold
        iou, iop = _box_iou_and_iop(person.bbox, bike.bbox)
        if iop < self.min_iop:
            return False, iop, iou, -1.0

        # 2. Person's bottom-center lies inside the motorcycle box expanded by a margin
        bcx = 0.5 * (px1 + px2)
        bcy = py2
        ex1 = bx1 - bw * self.expand_x
        ex2 = bx2 + bw * self.expand_x
        ey1 = by1 - bh * self.expand_y_top
        ey2 = by2 + bh * self.expand_y_bottom
        if not (ex1 <= bcx <= ex2 and ey1 <= bcy <= ey2):
            return False, iop, iou, -1.0

        # 3. Person's box is vertically positioned above the motorcycle's lower region
        pcy = 0.5 * (py1 + py2)
        center_ratio = (pcy - by1) / bh
        top_ratio = (py1 - by1) / bh
        if center_ratio > self.max_person_center_y_ratio or top_ratio > self.max_person_top_ratio:
            return False, iop, iou, -1.0

        # Assignment score for tie-breaking when a person fits two bikes
        bike_cx = 0.5 * (bx1 + bx2)
        horiz_penalty = abs(bcx - bike_cx) / bw
        score = iop + 0.5 * iou - 0.25 * horiz_penalty
        return True, iop, iou, score

    def associate(self, tracked_objects: list[TrackedObject]) -> FrameAssociationResult:
        """Bind each qualifying person to at most one motorcycle and smooth per-bike rider counts."""
        bikes = [o for o in tracked_objects if o.class_name.lower() == "motorcycle"]
        persons = [o for o in tracked_objects if o.class_name.lower() == "person"]

        bike_riders: dict[str, list[RiderBinding]] = {b.prefixed_id: [] for b in bikes}
        person_to_bike: dict[str, RiderBinding] = {}
        unbound_persons: list[TrackedObject] = []

        for person in persons:
            best_binding: RiderBinding | None = None
            for bike in bikes:
                ok, iop, iou, score = self._evaluate_pair(person, bike)
                if ok and (best_binding is None or score > best_binding.score):
                    best_binding = RiderBinding(
                        person=person,
                        bike_id=bike.prefixed_id,
                        iop=iop,
                        iou=iou,
                        score=score,
                    )

            if best_binding is not None:
                person_to_bike[person.prefixed_id] = best_binding
                bike_riders[best_binding.bike_id].append(best_binding)
            else:
                unbound_persons.append(person)

        bike_associations: dict[str, BikeAssociation] = {}
        for bike in bikes:
            riders = bike_riders[bike.prefixed_id]
            raw_count = len(riders)
            hist = self._count_history[bike.prefixed_id]
            hist.append(raw_count)
            smoothed = _recent_mode(hist)
            bike_associations[bike.prefixed_id] = BikeAssociation(
                bike=bike,
                riders=riders,
                raw_rider_count=raw_count,
                smoothed_rider_count=smoothed,
            )

        return FrameAssociationResult(
            bike_associations=bike_associations,
            person_to_bike=person_to_bike,
            unbound_persons=unbound_persons,
        )

    def update_fused_rider_count(
        self,
        bike_assoc: BikeAssociation,
        head_based_count: int,
    ) -> int:
        """Fuse person-based and head-based counts via max() and re-smooth with the mode."""
        fused_raw = max(bike_assoc.raw_rider_count, max(0, int(head_based_count)))
        hist = self._count_history[bike_assoc.bike.prefixed_id]
        if hist:
            hist[-1] = fused_raw
        else:
            hist.append(fused_raw)
        smoothed = _recent_mode(hist)
        bike_assoc.smoothed_rider_count = smoothed
        return smoothed


def is_triple_riding(smoothed_rider_count: int, threshold: int = 2) -> bool:
    """Return True when mode-smoothed fused rider count exceeds threshold (default > 2)."""
    return int(smoothed_rider_count) > int(threshold)


def color_for_bike(bike_id: str) -> tuple[int, int, int]:
    """Deterministic bright color per bike track ID."""
    digits = "".join(ch for ch in bike_id if ch.isdigit())
    idx = int(digits) if digits else sum(ord(c) for c in bike_id)
    return PALETTE[idx % len(PALETTE)]


def draw_rider_association_debug(
    frame: np.ndarray,
    tracked_objects: list[TrackedObject],
    assoc: FrameAssociationResult,
    video_timestamp_str: str,
) -> np.ndarray:
    """Draw debug overlay linking bound riders to their motorcycle with shared colors and lines."""
    canvas = frame.copy()

    # Non-bike, non-person vehicles in subtle green
    for obj in tracked_objects:
        cname = obj.class_name.lower()
        if cname in ("motorcycle", "person"):
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in obj.bbox]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (70, 170, 70), 1)
        cv2.putText(
            canvas,
            f"{obj.prefixed_id}",
            (x1, max(14, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (70, 170, 70),
            1,
            cv2.LINE_AA,
        )

    # Unbound persons (bystanders/pedestrians) in gray
    for person in assoc.unbound_persons:
        x1, y1, x2, y2 = [int(round(v)) for v in person.bbox]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (160, 160, 160), 1)
        cv2.putText(
            canvas,
            f"{person.prefixed_id} [unbound]",
            (x1, max(14, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )

    # Motorcycles and their bound riders with shared color + connector line
    for bike_id, ba in assoc.bike_associations.items():
        col = color_for_bike(bike_id)
        bx1, by1, bx2, by2 = [int(round(v)) for v in ba.bike.bbox]
        bcx, bcy = (bx1 + bx2) // 2, (by1 + by2) // 2

        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), col, 2)
        bike_lbl = f"{bike_id} riders={ba.smoothed_rider_count} (raw={ba.raw_rider_count})"
        (tw, th), _ = cv2.getTextSize(bike_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        ty1 = max(0, by1 - th - 6)
        cv2.rectangle(canvas, (bx1, ty1), (bx1 + tw + 6, ty1 + th + 6), col, -1)
        cv2.putText(canvas, bike_lbl, (bx1 + 3, ty1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1, cv2.LINE_AA)

        for rb in ba.riders:
            px1, py1, px2, py2 = [int(round(v)) for v in rb.person.bbox]
            pcx, pcy = (px1 + px2) // 2, (py1 + py2) // 2
            cv2.rectangle(canvas, (px1, py1), (px2, py2), col, 2)
            cv2.line(canvas, (pcx, pcy), (bcx, bcy), col, 2, cv2.LINE_AA)
            cv2.circle(canvas, (pcx, pcy), 4, col, -1)
            cv2.putText(
                canvas,
                f"{rb.person.prefixed_id}->{bike_id} ({rb.iop:.2f})",
                (px1, max(14, py1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                col,
                1,
                cv2.LINE_AA,
            )

    hud = f"Phase 2 Rider Debug | {video_timestamp_str}"
    cv2.rectangle(canvas, (6, 6), (min(canvas.shape[1] - 6, 330), 30), (20, 20, 20), -1)
    cv2.putText(canvas, hud, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas
