"""SQLAlchemy ORM models: cameras, vehicles, violations, evidence, verification."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from db.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Camera(Base):
    __tablename__ = "cameras"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    camera_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    location: Mapped[str | None] = mapped_column(String(256), nullable=True)
    source_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    fps: Mapped[float | None] = mapped_column(Float, nullable=True)
    video_start_time: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)

    vehicles: Mapped[list["Vehicle"]] = relationship(back_populates="camera", cascade="all, delete-orphan")
    violations: Mapped[list["Violation"]] = relationship(back_populates="camera", cascade="all, delete-orphan")


class Vehicle(Base):
    __tablename__ = "vehicles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    vehicle_uid: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    track_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    vehicle_type: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    camera_id: Mapped[str] = mapped_column(String(64), ForeignKey("cameras.camera_id"), nullable=False)
    source_video: Mapped[str] = mapped_column(String(256), nullable=False)
    run_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    first_seen_sec: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    last_seen_sec: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    first_seen_ts: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    last_seen_ts: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    max_rider_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    registration_number: Mapped[str] = mapped_column(String(32), default="Not Recognized", nullable=False)
    raw_ocr_text: Mapped[str | None] = mapped_column(String(64), nullable=True)
    plate_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)

    camera: Mapped["Camera"] = relationship(back_populates="vehicles")
    violations: Mapped[list["Violation"]] = relationship(back_populates="vehicle", cascade="all, delete-orphan")


class Violation(Base):
    __tablename__ = "violations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    camera_id: Mapped[str] = mapped_column(String(64), ForeignKey("cameras.camera_id"), nullable=False)
    vehicle_id: Mapped[int] = mapped_column(Integer, ForeignKey("vehicles.id"), nullable=False)
    track_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    vehicle_type: Mapped[str] = mapped_column(String(32), nullable=False)
    violation_type: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    registration_number: Mapped[str] = mapped_column(String(32), default="Not Recognized", index=True, nullable=False)
    raw_ocr_text: Mapped[str | None] = mapped_column(String(64), nullable=True)
    ocr_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    video_timestamp_sec: Mapped[float] = mapped_column(Float, nullable=False)
    video_timestamp_str: Mapped[str] = mapped_column(String(32), nullable=False)
    wall_timestamp: Mapped[datetime] = mapped_column(DateTime, index=True, nullable=False)
    frame_index: Mapped[int] = mapped_column(Integer, nullable=False)
    verification_status: Mapped[str] = mapped_column(
        String(32), default="Pending Review", index=True, nullable=False
    )
    source: Mapped[str] = mapped_column(String(32), default="pipeline", index=True, nullable=False)
    source_video: Mapped[str] = mapped_column(String(256), nullable=False)
    run_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)

    camera: Mapped["Camera"] = relationship(back_populates="violations")
    vehicle: Mapped["Vehicle"] = relationship(back_populates="violations")
    evidence: Mapped["Evidence | None"] = relationship(
        back_populates="violation", uselist=False, cascade="all, delete-orphan"
    )
    verifications: Mapped[list["Verification"]] = relationship(
        back_populates="violation", cascade="all, delete-orphan"
    )


class Evidence(Base):
    __tablename__ = "evidence"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("violations.event_id"), unique=True, index=True, nullable=False
    )
    original_image_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    annotated_image_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    plate_crop_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    video_clip_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    json_record_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    sharpness_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    metadata_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)

    violation: Mapped["Violation"] = relationship(back_populates="evidence")


class Verification(Base):
    __tablename__ = "verification"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[str] = mapped_column(String(64), ForeignKey("violations.event_id"), index=True, nullable=False)
    decision: Mapped[str] = mapped_column(String(32), nullable=False)
    previous_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    corrected_registration: Mapped[str | None] = mapped_column(String(32), nullable=True)
    reviewer_name: Mapped[str] = mapped_column(String(64), default="reviewer", nullable=False)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    verified_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)

    violation: Mapped["Violation"] = relationship(back_populates="verifications")
