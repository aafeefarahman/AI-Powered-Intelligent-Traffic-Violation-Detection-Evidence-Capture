"""Phase 3 unit tests: crop guards, tightened head-count, unknown hard-rule, and synthetic triple riding."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import load_config
from core.helmet import (
    HelmetDetection,
    HelmetDetector,
    RiderHelmetResult,
    _normalize_helmet_class,
    compute_head_box,
    count_confident_no_helmet_in_window,
    filter_head_detections_for_bike,
    is_confident_no_helmet,
)
from core.rider_association import RiderAssociator, is_triple_riding
from core.tracker import TrackedObject


def _obj(pid: str, cls: str, bbox: tuple[float, float, float, float]) -> TrackedObject:
    return TrackedObject(prefixed_id=pid, raw_track_id=1, class_name=cls, confidence=0.9, bbox=bbox)


def test_normalize_helmet_class_variants():
    assert _normalize_helmet_class("With Helmet") == "helmet"
    assert _normalize_helmet_class("With helmet") == "helmet"
    assert _normalize_helmet_class("Without Helmet") == "no_helmet"
    assert _normalize_helmet_class("  Without helmet") == "no_helmet"


def test_tiny_crop_is_skipped_below_min_crop_size_px():
    cfg = load_config()
    det = HelmetDetector(cfg)
    blank = np.zeros((200, 200, 3), dtype=np.uint8)

    dets, skipped = det.detect_on_crop(blank, (10, 10, 26, 26), crop_source="head_crop")
    assert skipped is True
    assert dets == []

    hbox = compute_head_box((5, 5, 65, 145), blank.shape, head_top_ratio=0.45, padding_ratio=0.15)
    assert hbox[0] >= 0 and hbox[1] >= 0 and hbox[2] <= 200 and hbox[3] <= 200


def test_unknown_never_counts_toward_no_helmet_violation_or_window():
    """Hard rule: 'unknown' must NEVER produce a no-helmet violation or count toward the temporal window."""
    unk = RiderHelmetResult(
        person_id="PER_001",
        bike_id="BIKE_001",
        head_crop_box=(0, 0, 50, 50),
        head_crop_size=(50, 50),
        skipped_tiny=False,
        status="unknown",
        confidence=0.99,  # even with high dummy confidence, status='unknown' is rejected
        method="head_crop",
    )
    assert is_confident_no_helmet(unk, min_conf=0.25) is False

    # 8 unknown frames -> 0 positive frames
    cnt_unk, avg_unk = count_confident_no_helmet_in_window([("unknown", 0.9)] * 8, min_conf=0.25, window_m=8)
    assert cnt_unk == 0
    assert avg_unk == 0.0

    # 4 confident no_helmet + 4 unknown -> only 4 count (< temporal_n=5)
    obs = [("no_helmet", 0.70)] * 4 + [("unknown", 0.99)] * 4
    cnt_mix, _ = count_confident_no_helmet_in_window(obs, min_conf=0.25, window_m=8)
    assert cnt_mix == 4

    # 5 confident no_helmet + 3 unknown -> 5 count (>= temporal_n=5)
    obs_ok = [("no_helmet", 0.70)] * 5 + [("unknown", 0.0)] * 3
    cnt_ok, avg_ok = count_confident_no_helmet_in_window(obs_ok, min_conf=0.25, window_m=8)
    assert cnt_ok == 5
    assert avg_ok >= 0.70


def test_tightened_head_filter_rejects_background_and_other_bike_heads():
    bike_box = (100.0, 200.0, 200.0, 340.0)
    rider_boxes = [(110.0, 120.0, 190.0, 310.0)]
    other_bike = (115.0, 50.0, 195.0, 115.0)

    valid_head = HelmetDetection("helmet", "With Helmet", 0.8, (130, 125, 165, 160), "bike_rider_crop")
    outside_x = HelmetDetection("helmet", "With Helmet", 0.8, (70, 125, 95, 160), "bike_rider_crop")
    other_bike_head = HelmetDetection("helmet", "With Helmet", 0.8, (140, 65, 170, 95), "bike_rider_crop")

    kept = filter_head_detections_for_bike(
        [valid_head, outside_x, other_bike_head],
        bike_bbox=bike_box,
        rider_bboxes=rider_boxes,
        other_bike_boxes=[other_bike],
    )
    assert kept == [valid_head]


def test_fused_rider_count_uses_max_and_mode_smoothing_synthetic():
    """[SYNTHETIC TEST] Verify head-count fusion + triple-riding trigger on synthetic merged-rider scenario."""
    cfg = load_config()
    assoc = RiderAssociator(cfg=cfg, fps=30.0, stride=2)
    bike = _obj("BIKE_001", "motorcycle", (100, 200, 240, 360))
    r1 = _obj("PER_001", "person", (110, 130, 180, 320))
    r2 = _obj("PER_002", "person", (150, 135, 225, 320))

    for _ in range(5):
        res = assoc.associate([bike, r1, r2])
        ba = res.bike_associations["BIKE_001"]
        smoothed = assoc.update_fused_rider_count(ba, head_based_count=3)

    assert smoothed == 3
    assert is_triple_riding(smoothed, threshold=2) is True
    assert is_triple_riding(2, threshold=2) is False
