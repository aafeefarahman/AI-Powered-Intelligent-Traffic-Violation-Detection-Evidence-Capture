"""Evidence Gallery: responsive thumbnail grid with click-to-inspect full record."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_theme import fetch_violations_dicts, render_top_bar, status_chip_html  # noqa: E402

GALLERY_PAGE_SIZE = 9


def main() -> None:
    render_top_bar()
    st.subheader("Evidence Gallery")

    rows = fetch_violations_dicts()
    if not rows:
        st.info("No captured evidence yet. Process a video in Live Monitor first.")
        return

    total_pages = max(1, (len(rows) + GALLERY_PAGE_SIZE - 1) // GALLERY_PAGE_SIZE)
    page = st.number_input("Gallery Page", min_value=1, max_value=total_pages, value=1, step=1) if total_pages > 1 else 1
    page_items = rows[(page - 1) * GALLERY_PAGE_SIZE : page * GALLERY_PAGE_SIZE]

    cols = st.columns(3)
    for idx, item in enumerate(page_items):
        with cols[idx % 3]:
            with st.container(border=True):
                thumb = item.get("annotated_image_path") or item.get("original_image_path")
                if thumb and Path(thumb).exists():
                    st.image(thumb, use_container_width=True)
                else:
                    st.info("Image missing")
                st.markdown(
                    f"""
                    <div class="ta-card-meta">
                      <span><strong>{item['violation_type']}</strong></span>
                      <span class="ta-badge">{item['confidence']:.2f}</span>
                    </div>
                    <div class="ta-card-meta" style="margin-bottom:8px;">
                      <span style="color:#8B97AB">{item['vehicle_id']} · {item['registration_number']}</span>
                      {status_chip_html(item['verification_status'])}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button("Open Full Record", key=f"gal_{item['event_id']}", use_container_width=True):
                    st.session_state["gallery_selected_event"] = item["event_id"]

    sel_id = st.session_state.get("gallery_selected_event")
    if sel_id:
        match = next((r for r in rows if r["event_id"] == sel_id), None)
        if match:
            st.divider()
            st.subheader(f"Full Evidence Record: {match['event_id']}")
            c1, c2, c3 = st.columns([1.4, 1.4, 1.2])
            with c1:
                if match.get("annotated_image_path") and Path(match["annotated_image_path"]).exists():
                    st.image(match["annotated_image_path"], caption="Annotated Frame", use_container_width=True)
            with c2:
                if match.get("original_image_path") and Path(match["original_image_path"]).exists():
                    st.image(match["original_image_path"], caption="Vehicle + Rider Crop", use_container_width=True)
                if match.get("plate_crop_path") and Path(match["plate_crop_path"]).exists():
                    st.image(match["plate_crop_path"], caption=f"Plate: {match['registration_number']}", use_container_width=True)
            with c3:
                if match.get("video_clip_path") and Path(match["video_clip_path"]).exists():
                    st.video(match["video_clip_path"])
                if match.get("metadata_json"):
                    st.json(json.loads(match["metadata_json"]))


main()
