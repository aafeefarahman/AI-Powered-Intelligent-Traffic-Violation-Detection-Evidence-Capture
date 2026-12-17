"""Phase 2 unit tests: geometric rider-to-bike association, tie-breaking, and mode smoothing."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import load_config
from core.rider_association import RiderAssociator
from core.tracker import TrackedObject


def _obj(pid: str, cls: str, bbox: tuple[float, float, float, float]) -> TrackedObject:
    return TrackedObject(prefixed_id=pid, raw_track_id=1, class_name=cls, confidence=0.9, bbox=bbox)


def test_rider_bound_while_nearby_bystander_rejected():
    cfg = load_config()
    assoc = RiderAssociator(cfg=cfg, fps=30.0, stride=2)

    bike = _obj("BIKE_001", "motorcycle", (100, 200, 220, 340))
    rider = _obj("PER_001", "person", (120, 140, 205, 310))
    bystander_side = _obj("PER_002", "person", (245, 160, 310, 350))
    bystander_low = _obj("PER_003", "person", (110, 305, 200, 440))

    res = assoc.associate([bike, rider, bystander_side, bystander_low])
    assert list(res.person_to_bike.keys()) == ["PER_001"]
    assert res.person_to_bike["PER_001"].bike_id == "BIKE_001"
    assert res.bike_associations["BIKE_001"].raw_rider_count == 1
    assert {p.prefixed_id for p in res.unbound_persons} == {"PER_002", "PER_003"}


def test_person_fitting_two_bikes_assigned_to_better_score_only():
    cfg = load_config()
    assoc = RiderAssociator(cfg=cfg, fps=30.0, stride=2)

    bike1 = _obj("BIKE_001", "motorcycle", (100, 200, 220, 340))
    bike2 = _obj("BIKE_002", "motorcycle", (175, 205, 295, 345))
    # Person overlaps both, but sits centered squarely on BIKE_001
    rider = _obj("PER_001", "person", (120, 140, 205, 310))

    res = assoc.associate([bike1, bike2, rider])
    assert len(res.person_to_bike) == 1
    assert res.person_to_bike["PER_001"].bike_id == "BIKE_001"
    assert res.bike_associations["BIKE_001"].raw_rider_count == 1
    assert res.bike_associations["BIKE_002"].raw_rider_count == 0


def test_rider_count_mode_smoothing_ignores_one_frame_spike():
    cfg = load_config()
    assoc = RiderAssociator(cfg=cfg, fps=30.0, stride=2)
    bike = _obj("BIKE_001", "motorcycle", (100, 200, 220, 340))
    r1 = _obj("PER_001", "person", (115, 140, 185, 310))
    r2 = _obj("PER_002", "person", (145, 145, 210, 310))
    r3 = _obj("PER_003", "person", (130, 150, 195, 305))

    # 4 frames with 2 riders
    for _ in range(4):
        res = assoc.associate([bike, r1, r2])
    assert res.bike_associations["BIKE_001"].smoothed_rider_count == 2

    # 1-frame transient spike to 3 riders -> mode stays 2
    res_spike = assoc.associate([bike, r1, r2, r3])
    assert res_spike.bike_associations["BIKE_001"].raw_rider_count == 3
    assert res_spike.bike_associations["BIKE_001"].smoothed_rider_count == 2
