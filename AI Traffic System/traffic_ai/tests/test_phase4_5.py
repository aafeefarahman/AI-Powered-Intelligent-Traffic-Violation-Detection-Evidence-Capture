"""Unit tests for ViolationEngine (N-of-M, dedupe), Plate OCR normalization/validation, and retention cleanup."""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import load_config
from core.evidence import cleanup_expired_evidence
from core.helmet import BikeHelmetEvaluation, RiderHelmetResult
from core.plate import merge_multiline_ocr, normalize_and_validate_plate
from core.rider_association import BikeAssociation, RiderBinding
from core.tracker import TrackedObject
from core.violation_engine import ViolationEngine


def _make_bike_and_eval(
    bike_id: str,
    bbox: tuple[float, float, float, float],
    helmet_status: str,
    helmet_conf: float,
    smoothed_riders: int = 1,
):
    bike = TrackedObject(bike_id, 1, "motorcycle", 0.9, bbox)
    person = TrackedObject("PER_001", 2, "person", 0.9, (bbox[0] + 5, bbox[1] - 40, bbox[2] - 5, bbox[3] - 20))
    rb = RiderBinding(person=person, bike_id=bike_id, iop=0.7, iou=0.5, score=0.9)
    ba = BikeAssociation(bike=bike, riders=[rb], raw_rider_count=1, smoothed_rider_count=smoothed_riders)
    hr = RiderHelmetResult("PER_001", bike_id, (10, 10, 50, 50), (40, 40), False, helmet_status, helmet_conf, "head_crop")
    he = BikeHelmetEvaluation(
        bike_id=bike_id,
        head_crop_results=[hr],
        bike_crop_rider_results=[],
        bike_crop_detections=[],
        filtered_head_detections=[],
        bike_crop_box=(0, 0, 100, 100),
        bike_crop_skipped_tiny=False,
        person_based_count=1,
        head_based_count=1,
        fused_raw_count=1,
    )
    return ba, he


def test_violation_engine_temporal_validation_and_dedupe():
    cfg = load_config()
    eng = ViolationEngine(cfg=cfg, fps=30.0, stride=3, run_id="TEST")
    frame = np.zeros((300, 300, 3), dtype=np.uint8)
    t0 = datetime(2026, 11, 28, 9, 0, 0)

    # 1-frame spike -> must NOT fire
    ba, he = _make_bike_and_eval("BIKE_001", (50, 100, 150, 240), "no_helmet", 0.80)
    assert eng.update(frame, 0, 0.0, t0, ba, he) == []

    # 8 unknown frames -> must NEVER fire
    for i in range(1, 9):
        ba_u, he_u = _make_bike_and_eval("BIKE_002", (160, 100, 260, 240), "unknown", 0.99)
        assert eng.update(frame, i * 3, i * 0.1, t0 + timedelta(seconds=i * 0.1), ba_u, he_u) == []

    # Sustained confident no_helmet -> fires exactly ONCE, then dedupes subsequent frames + spatial ID switch
    fired = []
    for i in range(1, 12):
        ba_nh, he_nh = _make_bike_and_eval("BIKE_001", (50, 100, 150, 240), "no_helmet", 0.85)
        fired.extend(eng.update(frame, i * 3, i * 0.1, t0 + timedelta(seconds=i * 0.1), ba_nh, he_nh))
    assert len(fired) == 1
    assert fired[0].violation_type == "No Helmet"

    # Simulated ID switch BIKE_099 at nearly identical bbox within cooldown -> suppressed by spatial dedupe
    fired_switch = []
    for i in range(12, 22):
        ba_sw, he_sw = _make_bike_and_eval("BIKE_099", (52, 102, 152, 242), "no_helmet", 0.85)
        fired_switch.extend(eng.update(frame, i * 3, i * 0.1, t0 + timedelta(seconds=i * 0.1), ba_sw, he_sw))
    assert fired_switch == []
    assert eng.suppressed_by_dedupe >= 1


def test_plate_multiline_merge_and_indian_validation():
    items = [
        ([[10, 40], [90, 40], [90, 70], [10, 70]], "PA6672", 0.88),
        ([[15, 5], [85, 5], [85, 32], [15, 32]], "TS 09", 0.92),
    ]
    raw, conf = merge_multiline_ocr(items)
    assert raw == "TS 09 PA6672"
    assert abs(conf - 0.90) < 1e-6
    assert normalize_and_validate_plate(raw) == "TS09PA6672"
    assert normalize_and_validate_plate("TSO9PA6672") == "TS09PA6672"
    assert normalize_and_validate_plate("22BH1234AB") == "22BH1234AB"
    assert normalize_and_validate_plate("BLURRY") == "Not Recognized"


def test_retention_cleanup_deletes_expired_dummy_file(tmp_path, monkeypatch):
    cfg = load_config()
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True)
    old_file = img_dir / "expired_dummy.jpg"
    fresh_file = img_dir / "fresh_dummy.jpg"
    old_file.write_text("old", encoding="utf-8")
    fresh_file.write_text("fresh", encoding="utf-8")

    old_ts = time.time() - (45 * 86400)
    os.utime(old_file, (old_ts, old_ts))

    cfg["paths"] = {
        "evidence_images_dir": str(img_dir),
        "evidence_clips_dir": str(tmp_path / "clips"),
        "evidence_plates_dir": str(tmp_path / "plates"),
        "evidence_records_dir": str(tmp_path / "records"),
    }
    deleted = cleanup_expired_evidence(retention_days=30, cfg=cfg)
    assert deleted == 1
    assert not old_file.exists()
    assert fresh_file.exists()
