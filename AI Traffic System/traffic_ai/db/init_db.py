"""Initialize database schema and seed default camera."""

from __future__ import annotations

from datetime import datetime

from core.config import ensure_directories, load_config
from db.crud import upsert_camera
from db.database import Base, engine, get_db_session


def init_database() -> None:
    """Create all tables and ensure default directories and default camera exist."""
    cfg = load_config()
    ensure_directories(cfg)
    Base.metadata.create_all(bind=engine)

    proj = cfg.get("project", {})
    start_raw = proj.get("default_video_start_time")
    start_dt = datetime.fromisoformat(start_raw) if start_raw else None

    with get_db_session() as session:
        upsert_camera(
            session=session,
            camera_id=proj.get("default_camera_id", "CAM_01"),
            name=proj.get("default_camera_name", "Main Junction Camera"),
            location=proj.get("default_camera_location", "Junction 01"),
            video_start_time=start_dt,
        )


if __name__ == "__main__":
    init_database()
    print("Database initialized successfully.")
