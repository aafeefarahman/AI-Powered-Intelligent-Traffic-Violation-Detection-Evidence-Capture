"""Phase 1 unit tests: class ID discovery, class-prefixed tracking, and temporal stride scaling."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import seconds_to_processed_frames
from core.detector import Detection, VehicleDetector
from core.tracker import TrackManager


def test_seconds_to_processed_frames_scales_with_stride():
    # 1.0 second at 30 fps: stride 1 -> 30 frames, stride 2 -> 15 frames, stride 3 -> 10 frames
    assert seconds_to_processed_frames(1.0, fps=30.0, stride=1) == 30
    assert seconds_to_processed_frames(1.0, fps=30.0, stride=2) == 15
    assert seconds_to_processed_frames(1.0, fps=30.0, stride=3) == 10


def test_track_manager_assigns_class_prefixed_ids():
    mgr = TrackManager()
    dets = [
        Detection(track_id=7, class_id=3, class_name="motorcycle", confidence=0.88, bbox=(10, 20, 50, 80)),
        Detection(track_id=12, class_id=2, class_name="car", confidence=0.91, bbox=(100, 120, 200, 220)),
        Detection(track_id=15, class_id=3, class_name="motorcycle", confidence=0.77, bbox=(60, 70, 90, 130)),
    ]
    tracked1 = mgr.update(dets, frame_index=0, video_sec=0.0)
    assert [t.prefixed_id for t in tracked1] == ["BIKE_001", "CAR_001", "BIKE_002"]

    # Same raw IDs on subsequent frame retain exact prefixed IDs
    tracked2 = mgr.update(dets, frame_index=2, video_sec=0.067)
    assert [t.prefixed_id for t in tracked2] == ["BIKE_001", "CAR_001", "BIKE_002"]
    assert mgr.tracks["BIKE_001"].processed_frames_seen == 2


def test_detector_reads_class_ids_dynamically():
    det = VehicleDetector()
    for expected in ("person", "bicycle", "car", "motorcycle", "bus", "truck"):
        assert any(det.names[cid] == expected for cid in det.target_class_ids)
