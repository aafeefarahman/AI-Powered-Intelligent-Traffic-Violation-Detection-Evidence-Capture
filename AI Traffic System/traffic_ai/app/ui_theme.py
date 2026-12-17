"""Shared dark-neutral theme CSS, slim top bar, status chips, and cached DB helpers."""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any

import streamlit as st

from core.worker import get_worker_status
from db.crud import get_overview_stats, list_cameras, list_violations
from db.database import get_db_session
from db.init_db import init_database

THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
  --bg: #0B0F17;
  --surface: #131924;
  --surface-2: #1A2232;
  --border: #252F42;
  --text: #E6EDF3;
  --muted: #8B97AB;
  --accent: #F59E0B;
  --accent-dim: rgba(245, 158, 11, 0.14);
  --green: #10B981;
  --red: #EF4444;
}

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}

.block-container {
  padding-top: 3.4rem !important;
  padding-bottom: 2rem !important;
  max-width: 1380px;
}

h1, h2, h3 {
  letter-spacing: -0.015em;
  font-weight: 600 !important;
  color: var(--text) !important;
}

/* Slim top bar */
.ta-topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 10px 16px;
  margin-bottom: 18px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
}
.ta-brand {
  font-size: 0.92rem;
  font-weight: 600;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: var(--text);
}
.ta-brand span {
  color: var(--accent);
}
.ta-status-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 0.76rem;
  font-weight: 600;
  letter-spacing: 0.03em;
  border: 1px solid var(--border);
  background: var(--surface-2);
  color: var(--muted);
}
.ta-status-pill.processing {
  color: var(--accent);
  border-color: rgba(245, 158, 11, 0.45);
  background: var(--accent-dim);
}
.ta-status-pill.error {
  color: var(--red);
  border-color: rgba(239, 68, 68, 0.45);
}
.ta-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: currentColor;
}

/* KPI grid */
.ta-kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 10px;
  margin-bottom: 18px;
}
.ta-kpi {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px 14px;
}
.ta-kpi-label {
  font-size: 0.68rem;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--muted);
  margin-bottom: 4px;
  white-space: nowrap;
}
.ta-kpi-value {
  font-size: 1.45rem;
  font-weight: 700;
  color: var(--text);
  line-height: 1.15;
}
.ta-kpi.accent .ta-kpi-value {
  color: var(--accent);
}

/* Status chips */
.ta-chip {
  display: inline-block;
  padding: 2px 9px;
  border-radius: 999px;
  font-size: 0.74rem;
  font-weight: 600;
  white-space: nowrap;
}
.ta-chip-pending {
  color: #FBBF24;
  background: rgba(245, 158, 11, 0.16);
  border: 1px solid rgba(245, 158, 11, 0.4);
}
.ta-chip-approved {
  color: #34D399;
  background: rgba(16, 185, 129, 0.16);
  border: 1px solid rgba(16, 185, 129, 0.4);
}
.ta-chip-rejected {
  color: #F87171;
  background: rgba(239, 68, 68, 0.16);
  border: 1px solid rgba(239, 68, 68, 0.4);
}
.ta-chip-unreadable {
  color: #CBD5E1;
  background: rgba(148, 163, 184, 0.16);
  border: 1px solid rgba(148, 163, 184, 0.35);
}

/* Scrollable HTML table for Violations */
.ta-table-wrap {
  width: 100%;
  overflow-x: auto;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  margin-bottom: 14px;
}
.ta-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.85rem;
}
.ta-table th {
  text-align: left;
  padding: 10px 12px;
  font-size: 0.74rem;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--muted);
  border-bottom: 1px solid var(--border);
  background: var(--surface-2);
  white-space: nowrap;
}
.ta-table td {
  padding: 9px 12px;
  border-bottom: 1px solid var(--border);
  color: var(--text);
  white-space: nowrap;
}
.ta-table tr:last-child td {
  border-bottom: none;
}

/* Gallery cards */
.ta-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 10px;
  margin-bottom: 12px;
}
.ta-card-meta {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  margin-top: 8px;
  font-size: 0.8rem;
}
.ta-badge {
  background: var(--accent-dim);
  color: var(--accent);
  border: 1px solid rgba(245, 158, 11, 0.4);
  border-radius: 4px;
  padding: 1px 6px;
  font-size: 0.72rem;
  font-weight: 600;
}

/* Buttons restyled away from default blue */
.stButton > button, .stDownloadButton > button {
  background-color: var(--surface-2) !important;
  color: var(--text) !important;
  border: 1px solid var(--border) !important;
  border-radius: 6px !important;
  font-weight: 500 !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: var(--accent) !important;
  color: var(--accent) !important;
}
.stButton > button[kind="primary"], .stFormSubmitButton > button {
  background-color: var(--accent) !important;
  color: #0B0F17 !important;
  border: 1px solid var(--accent) !important;
  font-weight: 600 !important;
}

img {
  max-width: 100% !important;
  height: auto !important;
  border-radius: 6px;
}
video {
  max-width: 100% !important;
  max-height: 540px !important;
  object-fit: contain;
  border-radius: 6px;
}

@media (max-width: 1024px) {
  .ta-kpi-grid {
    grid-template-columns: repeat(4, minmax(0, 1fr));
  }
}

@media (max-width: 640px) {
  .block-container {
    padding-left: 0.75rem !important;
    padding-right: 0.75rem !important;
  }
  .ta-kpi-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .ta-topbar {
    flex-direction: column;
    align-items: flex-start;
  }
}
</style>
"""


def inject_theme_css() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)


def render_top_bar() -> dict[str, Any]:
    """Render the slim top status bar and return current worker status."""
    status = get_worker_status()
    state = str(status.get("state", "idle")).lower()
    if state == "processing":
        pill_cls = "processing"
        pill_txt = f"PROCESSING · {status.get('video') or ''}"
    elif state == "error":
        pill_cls = "error"
        pill_txt = "ERROR"
    else:
        pill_cls = ""
        pill_txt = "IDLE"

    st.markdown(
        f"""
        <div class="ta-topbar">
          <div class="ta-brand">Traffic<span>AI</span> // Violation Monitor</div>
          <div class="ta-status-pill {pill_cls}">
            <span class="ta-dot"></span>
            <span>{html.escape(pill_txt)}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    return status


def status_chip_html(status: str) -> str:
    s = (status or "Pending Review").strip()
    low = s.lower()
    if "approved" in low:
        cls = "ta-chip-approved"
    elif "rejected" in low:
        cls = "ta-chip-rejected"
    elif "unreadable" in low:
        cls = "ta-chip-unreadable"
    else:
        cls = "ta-chip-pending"
    return f'<span class="ta-chip {cls}">{html.escape(s)}</span>'


@st.cache_data(ttl=5)
def fetch_overview_stats() -> dict[str, int]:
    init_database()
    with get_db_session() as session:
        return get_overview_stats(session)


@st.cache_data(ttl=5)
def fetch_camera_ids() -> list[str]:
    init_database()
    with get_db_session() as session:
        return [c.camera_id for c in list_cameras(session)]


@st.cache_data(ttl=5)
def fetch_violations_dicts() -> list[dict[str, Any]]:
    """Load violations + linked evidence/vehicle fields as plain serializable dicts."""
    init_database()
    with get_db_session() as session:
        rows = list_violations(session, include_smoke_test=False)
        out: list[dict[str, Any]] = []
        for v in rows:
            ev = v.evidence
            veh = v.vehicle
            out.append(
                {
                    "event_id": v.event_id,
                    "vehicle_id": v.track_id,
                    "vehicle_type": v.vehicle_type,
                    "camera_id": v.camera_id,
                    "violation_type": v.violation_type,
                    "registration_number": v.registration_number or "Not Recognized",
                    "raw_ocr_text": v.raw_ocr_text or "",
                    "ocr_confidence": float(v.ocr_confidence or 0.0),
                    "confidence": float(v.confidence),
                    "rider_count": int(veh.max_rider_count) if veh else 0,
                    "video_timestamp_sec": float(v.video_timestamp_sec),
                    "video_timestamp_str": v.video_timestamp_str,
                    "wall_timestamp": v.wall_timestamp,
                    "wall_timestamp_str": v.wall_timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    "verification_status": v.verification_status,
                    "source_video": v.source_video,
                    "original_image_path": ev.original_image_path if ev else None,
                    "annotated_image_path": ev.annotated_image_path if ev else None,
                    "plate_crop_path": ev.plate_crop_path if ev else None,
                    "video_clip_path": ev.video_clip_path if ev else None,
                    "json_record_path": ev.json_record_path if ev else None,
                    "metadata_json": ev.metadata_json if ev else None,
                    "sharpness_score": float(ev.sharpness_score or 0.0) if ev else 0.0,
                    "verifications": [
                        {
                            "decision": ver.decision,
                            "reviewer": ver.reviewer_name,
                            "notes": ver.notes or "",
                            "corrected_registration": ver.corrected_registration or "",
                            "verified_at": ver.verified_at.strftime("%Y-%m-%d %H:%M:%S"),
                        }
                        for ver in v.verifications
                    ],
                }
            )
        return out
