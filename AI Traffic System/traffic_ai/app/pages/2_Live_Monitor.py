"""Live Monitor: upload MP4/AVI, run background pipeline with non-blocking fragment polling, play H.264 output."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import cv2
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_theme import render_top_bar  # noqa: E402
from core.config import load_config, resolve_path  # noqa: E402
from core.worker import (  # noqa: E402
    get_worker_status,
    is_worker_running,
    reset_worker_status,
    start_background_pipeline,
)


def _validate_video_file(path: Path) -> str | None:
    """Return error message if video is empty or unreadable by OpenCV, else None."""
    if not path.exists() or path.stat().st_size == 0:
        return f"Uploaded file '{path.name}' is empty."
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return f"Cannot open '{path.name}'. The file appears corrupt or uses an unsupported codec."
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return f"'{path.name}' contains no readable video frames."
    return None


@st.fragment(run_every=2)
def _render_live_progress_and_output(annotated_dir: Path) -> None:
    status = get_worker_status()
    state = status.get("state", "idle")
    cur = int(status.get("current_frame", 0) or 0)
    tot = int(status.get("total_frames", 0) or 0)
    fps = float(status.get("fps", 0.0) or 0.0)
    ev_found = int(status.get("events_found", 0) or 0)

    m1, m2, m3 = st.columns(3)
    m1.metric("Frames", f"{cur} / {tot}" if tot else "0 / 0")
    m2.metric("Processed FPS", f"{fps:.2f}")
    m3.metric("Events Found", ev_found)

    if state == "processing":
        pct = min(1.0, max(0.0, cur / max(1, tot)))
        st.progress(pct, text=status.get("message", "Processing..."))
    elif state == "error":
        st.error(f"Pipeline error: {status.get('error') or status.get('message')}")
    elif state == "completed":
        st.cache_data.clear()
        st.success(status.get("message", "Processing complete."))

    st.subheader("Annotated Output Video")
    out_videos = sorted(
        [p for p in annotated_dir.glob("*_h264.mp4") if "phase2_debug" not in p.name],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not out_videos:
        out_videos = sorted(annotated_dir.glob("*_h264.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)

    if out_videos:
        chosen_vid = st.selectbox("Select processed output", out_videos, format_func=lambda p: p.name)
        st.video(str(chosen_vid))
    else:
        st.info("No annotated H.264 output video generated yet.")


def main() -> None:
    render_top_bar()
    st.subheader("Live Monitor")

    cfg = load_config()
    uploads_dir = resolve_path(cfg.get("paths", {}).get("uploads_dir", "data/uploads"))
    uploads_dir.mkdir(parents=True, exist_ok=True)
    annotated_dir = resolve_path(cfg.get("paths", {}).get("annotated_outputs_dir", "data/outputs/annotated"))
    annotated_dir.mkdir(parents=True, exist_ok=True)

    col_up, col_cfg = st.columns([2, 1])
    with col_up:
        uploaded = st.file_uploader("Upload traffic video (MP4 / AVI)", type=["mp4", "avi", "mov"])
        existing_clips = sorted(
            [p for p in uploads_dir.iterdir() if p.is_file() and p.suffix.lower() in (".mp4", ".avi", ".mov")],
            key=lambda p: p.name,
        )
        selected_existing = st.selectbox(
            "Or select an uploaded clip",
            options=[None] + existing_clips,
            format_func=lambda p: "-- Select clip --" if p is None else p.name,
        )

    with col_cfg:
        cam_id = st.text_input("Camera ID", value=cfg.get("project", {}).get("default_camera_id", "CAM_01"))
        stride = st.number_input("Frame stride", min_value=1, max_value=10, value=int(cfg.get("tracking", {}).get("frame_stride_cpu", 3)))
        start_time_str = st.text_input(
            "Video start time (ISO-8601)",
            value=cfg.get("project", {}).get("default_video_start_time", "2026-11-28T09:00:00"),
        )

    target_path: Path | None = None
    if uploaded is not None:
        dest = uploads_dir / Path(uploaded.name).name
        sig = (uploaded.name, uploaded.size)
        if st.session_state.get("last_uploaded_sig") != sig or not dest.exists():
            dest.write_bytes(uploaded.getbuffer())
            st.session_state["last_uploaded_sig"] = sig
        err = _validate_video_file(dest)
        if err:
            st.error(err)
        else:
            target_path = dest
            st.caption(f"Ready: {dest.name} ({dest.stat().st_size / (1024 * 1024):.2f} MB)")
    elif selected_existing is not None:
        err = _validate_video_file(selected_existing)
        if err:
            st.error(err)
        else:
            target_path = selected_existing
            st.caption(f"Selected: {selected_existing.name}")

    busy = is_worker_running()
    b1, b2 = st.columns([1.4, 1])
    with b1:
        start_clicked = st.button(
            "Start Processing",
            type="primary",
            disabled=busy or target_path is None,
            use_container_width=True,
        )
    with b2:
        if st.button("Reset Status", disabled=busy, use_container_width=True):
            reset_worker_status()
            st.rerun()

    if busy:
        st.info("A video is currently processing in the background. Progress updates every 2 seconds below.")
    elif target_path is None:
        st.caption("Upload a valid MP4/AVI or select an existing clip above to enable Start Processing.")

    if start_clicked and target_path is not None:
        try:
            parsed_start = datetime.fromisoformat(start_time_str.strip())
        except ValueError:
            st.error("Invalid start time format. Use ISO-8601 such as 2026-11-28T09:00:00.")
            st.stop()
        started = start_background_pipeline(
            video_path=target_path,
            camera_id=cam_id.strip() or "CAM_01",
            video_start_time=parsed_start,
            stride=int(stride),
        )
        if started:
            st.cache_data.clear()
            st.rerun()
        else:
            st.warning("A pipeline job is already running.")

    st.divider()
    st.caption("Processing Status")
    _render_live_progress_and_output(annotated_dir)


main()
