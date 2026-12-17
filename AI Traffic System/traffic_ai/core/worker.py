"""Background worker thread runner with file-backed progress state for Streamlit polling."""

from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from core.config import PROJECT_ROOT
from core.pipeline import run_full_pipeline

STATUS_FILE = PROJECT_ROOT / "data" / "worker_status.json"
_LOCK = threading.Lock()
_ACTIVE_THREAD: threading.Thread | None = None


def _write_status(payload: dict[str, Any]) -> None:
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATUS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(STATUS_FILE)


def get_worker_status() -> dict[str, Any]:
    """Read current background worker status cleanly; recover from stale processing states."""
    with _LOCK:
        if not STATUS_FILE.exists():
            return {
                "state": "idle",
                "video": None,
                "current_frame": 0,
                "total_frames": 0,
                "fps": 0.0,
                "events_found": 0,
                "message": "Idle",
                "annotated_video_path": None,
                "error": None,
                "updated_at": None,
            }
        try:
            data = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {"state": "idle", "message": "Idle", "error": None}
        if data.get("state") == "processing" and not is_worker_running():
            data["state"] = "idle"
            data["message"] = "Idle (previous run interrupted)"
        return data


def reset_worker_status() -> None:
    """Reset status file to idle when no background thread is active."""
    with _LOCK:
        if is_worker_running():
            return
        _write_status(
            {
                "state": "idle",
                "video": None,
                "current_frame": 0,
                "total_frames": 0,
                "fps": 0.0,
                "events_found": 0,
                "message": "Idle",
                "annotated_video_path": None,
                "error": None,
                "updated_at": datetime.now().isoformat(),
            }
        )


def is_worker_running() -> bool:
    return _ACTIVE_THREAD is not None and _ACTIVE_THREAD.is_alive()


def start_background_pipeline(
    video_path: str | Path,
    camera_id: str | None = None,
    video_start_time: datetime | None = None,
    stride: int = 3,
) -> bool:
    """Launch run_full_pipeline in a background daemon thread. Returns False if already busy."""
    global _ACTIVE_THREAD
    with _LOCK:
        if _ACTIVE_THREAD is not None and _ACTIVE_THREAD.is_alive():
            return False

        _write_status(
            {
                "state": "processing",
                "video": Path(video_path).name,
                "current_frame": 0,
                "total_frames": 0,
                "fps": 0.0,
                "events_found": 0,
                "message": "Starting pipeline...",
                "annotated_video_path": None,
                "error": None,
                "updated_at": datetime.now().isoformat(),
            }
        )

        def _worker() -> None:
            def _on_progress(cur: int, tot: int, fps: float, ev_cnt: int, msg: str) -> None:
                with _LOCK:
                    _write_status(
                        {
                            "state": "processing",
                            "video": Path(video_path).name,
                            "current_frame": cur,
                            "total_frames": tot,
                            "fps": round(fps, 2),
                            "events_found": ev_cnt,
                            "message": msg,
                            "annotated_video_path": None,
                            "error": None,
                            "updated_at": datetime.now().isoformat(),
                        }
                    )

            try:
                res = run_full_pipeline(
                    video_path=video_path,
                    camera_id=camera_id,
                    video_start_time=video_start_time,
                    stride_override=stride,
                    progress_callback=_on_progress,
                )
                with _LOCK:
                    _write_status(
                        {
                            "state": "completed",
                            "video": res.source_video,
                            "current_frame": res.total_frames,
                            "total_frames": res.total_frames,
                            "fps": round(res.end_to_end_fps, 2),
                            "events_found": len(res.events_created),
                            "message": f"Completed: {len(res.events_created)} event(s) logged in {res.elapsed_seconds:.1f}s",
                            "annotated_video_path": res.annotated_video_path,
                            "error": None,
                            "updated_at": datetime.now().isoformat(),
                        }
                    )
            except Exception as exc:
                with _LOCK:
                    _write_status(
                        {
                            "state": "error",
                            "video": Path(video_path).name,
                            "current_frame": 0,
                            "total_frames": 0,
                            "fps": 0.0,
                            "events_found": 0,
                            "message": f"Failed: {exc}",
                            "annotated_video_path": None,
                            "error": str(exc),
                            "updated_at": datetime.now().isoformat(),
                        }
                    )

        _ACTIVE_THREAD = threading.Thread(target=_worker, daemon=True)
        _ACTIVE_THREAD.start()
        return True
