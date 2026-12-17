"""Per-video class-prefixed temporary track ID manager."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.detector import Detection


DEFAULT_PREFIXES: dict[str, str] = {
    "person": "PER",
    "bicycle": "BIC",
    "motorcycle": "BIKE",
    "car": "CAR",
    "bus": "BUS",
    "truck": "TRK",
}


@dataclass(slots=True)
class TrackedObject:
    """Detection enriched with a stable class-prefixed temporary per-video ID."""

    prefixed_id: str
    raw_track_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]


@dataclass
class TrackState:
    """Lifecycle metadata for a single tracked object in the current video."""

    prefixed_id: str
    raw_track_id: int
    class_name: str
    first_seen_sec: float
    last_seen_sec: float
    processed_frames_seen: int = 0
    max_rider_count: int = 0
    last_bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    history: list[tuple[int, tuple[float, float, float, float]]] = field(default_factory=list)


class TrackManager:
    """Assigns sequential class-prefixed IDs (e.g. BIKE_001, CAR_001) per video."""

    def __init__(self, id_prefixes: dict[str, str] | None = None) -> None:
        self.prefixes: dict[str, str] = {**DEFAULT_PREFIXES, **(id_prefixes or {})}
        self._counters: dict[str, int] = {}
        self._raw_to_prefixed: dict[int, str] = {}
        self.tracks: dict[str, TrackState] = {}

    def _next_id(self, class_name: str) -> str:
        prefix = self.prefixes.get(class_name.lower(), class_name[:3].upper())
        next_num = self._counters.get(prefix, 0) + 1
        self._counters[prefix] = next_num
        return f"{prefix}_{next_num:03d}"

    def update(
        self,
        detections: list[Detection],
        frame_index: int,
        video_sec: float,
    ) -> list[TrackedObject]:
        """Map raw ByteTrack IDs to class-prefixed IDs and update track histories."""
        tracked: list[TrackedObject] = []
        for det in detections:
            if det.track_id is None:
                continue

            prefixed = self._raw_to_prefixed.get(det.track_id)
            if prefixed is None:
                prefixed = self._next_id(det.class_name)
                self._raw_to_prefixed[det.track_id] = prefixed
                self.tracks[prefixed] = TrackState(
                    prefixed_id=prefixed,
                    raw_track_id=det.track_id,
                    class_name=det.class_name,
                    first_seen_sec=video_sec,
                    last_seen_sec=video_sec,
                )

            state = self.tracks[prefixed]
            state.last_seen_sec = video_sec
            state.processed_frames_seen += 1
            state.last_bbox = det.bbox
            state.history.append((frame_index, det.bbox))

            tracked.append(
                TrackedObject(
                    prefixed_id=prefixed,
                    raw_track_id=det.track_id,
                    class_name=state.class_name,
                    confidence=det.confidence,
                    bbox=det.bbox,
                )
            )
        return tracked

    def get_vehicle_tracks(self) -> list[TrackState]:
        """Return all non-person tracked vehicles."""
        return [t for t in self.tracks.values() if t.class_name.lower() != "person"]
