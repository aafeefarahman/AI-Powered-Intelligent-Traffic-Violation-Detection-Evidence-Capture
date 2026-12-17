"""CRUD operations for cameras, vehicles, violations, evidence, and verification."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from db.models import Camera, Evidence, Vehicle, Verification, Violation


def upsert_camera(
    session: Session,
    camera_id: str,
    name: str,
    location: str | None = None,
    source_path: str | None = None,
    fps: float | None = None,
    video_start_time: datetime | None = None,
) -> Camera:
    """Create or update a camera row."""
    cam = session.scalar(select(Camera).where(Camera.camera_id == camera_id))
    if cam is None:
        cam = Camera(
            camera_id=camera_id,
            name=name,
            location=location,
            source_path=source_path,
            fps=fps,
            video_start_time=video_start_time,
        )
        session.add(cam)
        session.flush()
    else:
        cam.name = name
        if location is not None:
            cam.location = location
        if source_path is not None:
            cam.source_path = source_path
        if fps is not None:
            cam.fps = fps
        if video_start_time is not None:
            cam.video_start_time = video_start_time
        session.flush()
    return cam


def upsert_vehicle(
    session: Session,
    vehicle_uid: str,
    track_id: str,
    vehicle_type: str,
    camera_id: str,
    source_video: str,
    run_id: str,
    first_seen_sec: float,
    last_seen_sec: float,
    first_seen_ts: datetime | None = None,
    last_seen_ts: datetime | None = None,
    max_rider_count: int = 0,
    registration_number: str = "Not Recognized",
    raw_ocr_text: str | None = None,
    plate_confidence: float | None = None,
) -> Vehicle:
    """Insert or update a tracked vehicle record."""
    veh = session.scalar(select(Vehicle).where(Vehicle.vehicle_uid == vehicle_uid))
    if veh is None:
        veh = Vehicle(
            vehicle_uid=vehicle_uid,
            track_id=track_id,
            vehicle_type=vehicle_type,
            camera_id=camera_id,
            source_video=source_video,
            run_id=run_id,
            first_seen_sec=first_seen_sec,
            last_seen_sec=last_seen_sec,
            first_seen_ts=first_seen_ts,
            last_seen_ts=last_seen_ts,
            max_rider_count=max_rider_count,
            registration_number=registration_number,
            raw_ocr_text=raw_ocr_text,
            plate_confidence=plate_confidence,
        )
        session.add(veh)
        session.flush()
    else:
        veh.last_seen_sec = max(veh.last_seen_sec, last_seen_sec)
        veh.max_rider_count = max(veh.max_rider_count, max_rider_count)
        if registration_number and registration_number != "Not Recognized":
            veh.registration_number = registration_number
            veh.plate_confidence = plate_confidence
        if raw_ocr_text:
            veh.raw_ocr_text = raw_ocr_text
        if last_seen_ts is not None:
            veh.last_seen_ts = last_seen_ts
        session.flush()
    return veh


def create_violation_with_evidence(
    session: Session,
    violation_data: dict[str, Any],
    evidence_data: dict[str, Any] | None = None,
) -> Violation:
    """Create a Violation (always starting as Pending Review) and optional Evidence row."""
    payload = dict(violation_data)
    payload["verification_status"] = "Pending Review"  # Rule 4: never auto-issue fines or declare guilt
    viol = Violation(**payload)
    session.add(viol)
    session.flush()

    if evidence_data is not None:
        ev = Evidence(event_id=viol.event_id, **evidence_data)
        session.add(ev)
        session.flush()
    return viol


def list_violations(
    session: Session,
    violation_type: str | None = None,
    status: str | None = None,
    camera_id: str | None = None,
    registration_query: str | None = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
    include_smoke_test: bool = True,
) -> list[Violation]:
    """Query violations with optional dashboard filters."""
    stmt = (
        select(Violation)
        .options(joinedload(Violation.evidence), joinedload(Violation.verifications))
        .order_by(Violation.wall_timestamp.desc(), Violation.id.desc())
    )
    if not include_smoke_test:
        stmt = stmt.where(Violation.source != "smoke_test")
    if violation_type and violation_type != "All":
        stmt = stmt.where(Violation.violation_type == violation_type)
    if status and status != "All":
        stmt = stmt.where(Violation.verification_status == status)
    if camera_id and camera_id != "All":
        stmt = stmt.where(Violation.camera_id == camera_id)
    if registration_query:
        stmt = stmt.where(Violation.registration_number.ilike(f"%{registration_query.strip()}%"))
    if date_from:
        stmt = stmt.where(Violation.wall_timestamp >= date_from)
    if date_to:
        stmt = stmt.where(Violation.wall_timestamp <= date_to)
    return list(session.scalars(stmt).unique().all())


def record_verification(
    session: Session,
    event_id: str,
    decision: str,
    reviewer_name: str = "reviewer",
    notes: str | None = None,
    corrected_registration: str | None = None,
) -> Verification:
    """Persist human verification decision and update violation status."""
    viol = session.scalar(select(Violation).where(Violation.event_id == event_id))
    if viol is None:
        raise ValueError(f"Violation event_id={event_id!r} not found")

    previous_status = viol.verification_status
    viol.verification_status = decision
    if decision == "Plate Unreadable":
        viol.registration_number = "Not Recognized"
    elif corrected_registration and corrected_registration.strip():
        viol.registration_number = corrected_registration.strip().upper()

    ver = Verification(
        event_id=event_id,
        decision=decision,
        previous_status=previous_status,
        corrected_registration=corrected_registration.strip().upper() if corrected_registration else None,
        reviewer_name=reviewer_name,
        notes=notes,
        verified_at=datetime.now(timezone.utc),
    )
    session.add(ver)
    session.flush()
    return ver


def get_overview_stats(session: Session) -> dict[str, int]:
    """Compute overview dashboard KPIs."""
    total_vehicles = session.scalar(select(func.count(Vehicle.id))) or 0
    motorcycles = session.scalar(select(func.count(Vehicle.id)).where(Vehicle.vehicle_type == "motorcycle")) or 0
    unique_vehicles = session.scalar(select(func.count(func.distinct(Vehicle.vehicle_uid)))) or 0

    total_violations = session.scalar(select(func.count(Violation.id))) or 0
    no_helmet = session.scalar(select(func.count(Violation.id)).where(Violation.violation_type == "No Helmet")) or 0
    triple_riding = (
        session.scalar(select(func.count(Violation.id)).where(Violation.violation_type == "Triple Riding")) or 0
    )
    other_violations = max(0, total_violations - no_helmet - triple_riding)
    pending_review = (
        session.scalar(select(func.count(Violation.id)).where(Violation.verification_status == "Pending Review")) or 0
    )

    return {
        "total_vehicles": int(total_vehicles),
        "motorcycles": int(motorcycles),
        "unique_vehicles": int(unique_vehicles),
        "total_violations": int(total_violations),
        "no_helmet": int(no_helmet),
        "triple_riding": int(triple_riding),
        "other": int(other_violations),
        "pending_review": int(pending_review),
    }


def list_cameras(session: Session) -> list[Camera]:
    """Return all registered cameras."""
    return list(session.scalars(select(Camera).order_by(Camera.camera_id.asc())).all())
