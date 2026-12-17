"""Violations explorer: filters, colored status chips, detail panel, and CSV export."""

from __future__ import annotations

import html
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_theme import (  # noqa: E402
    fetch_camera_ids,
    fetch_violations_dicts,
    render_top_bar,
    status_chip_html,
)

PAGE_SIZE = 15


def main() -> None:
    render_top_bar()
    st.subheader("Violations")

    all_rows = fetch_violations_dicts()
    if not all_rows:
        st.info("No violations logged yet. Process a video in Live Monitor to populate this table.")
        return

    all_types = sorted({r["violation_type"] for r in all_rows})
    all_statuses = sorted({r["verification_status"] for r in all_rows})
    all_cams = ["All"] + sorted(set(fetch_camera_ids()) | {r["camera_id"] for r in all_rows})
    dates = [r["wall_timestamp"].date() for r in all_rows]
    min_d, max_d = min(dates), max(dates)

    # Filter rows (2 clean rows prevent tag truncation at desktop widths)
    f1, f2, f3 = st.columns([2, 2, 1])
    with f1:
        sel_types = st.multiselect("Violation Type", options=all_types, default=all_types)
    with f2:
        sel_statuses = st.multiselect("Verification Status", options=all_statuses, default=all_statuses)
    with f3:
        sel_cam = st.selectbox("Camera ID", options=all_cams)

    f4, f5 = st.columns([1.4, 2.6])
    with f4:
        date_range = st.date_input("Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
    with f5:
        reg_query = st.text_input("Registration Search", placeholder="e.g. TS09 or Not Recognized").strip().upper()

    # Apply filters
    start_d = date_range[0] if isinstance(date_range, (tuple, list)) and len(date_range) >= 1 else min_d
    end_d = date_range[1] if isinstance(date_range, (tuple, list)) and len(date_range) >= 2 else start_d

    filtered = []
    for r in all_rows:
        if sel_types and r["violation_type"] not in sel_types:
            continue
        if sel_statuses and r["verification_status"] not in sel_statuses:
            continue
        if sel_cam != "All" and r["camera_id"] != sel_cam:
            continue
        d_val = r["wall_timestamp"].date()
        if d_val < start_d or d_val > end_d:
            continue
        if reg_query and reg_query not in r["registration_number"].upper():
            continue
        filtered.append(r)

    top_left, top_right = st.columns([3, 1])
    with top_left:
        st.caption(f"Showing {len(filtered)} of {len(all_rows)} violation events")
    with top_right:
        export_df = pd.DataFrame(
            [
                {
                    "Event ID": r["event_id"],
                    "Vehicle ID": r["vehicle_id"],
                    "Registration": r["registration_number"],
                    "Violation": r["violation_type"],
                    "Timestamp": r["wall_timestamp_str"],
                    "Video Timestamp": r["video_timestamp_str"],
                    "Camera ID": r["camera_id"],
                    "Confidence": round(r["confidence"], 3),
                    "Status": r["verification_status"],
                }
                for r in filtered
            ]
        )
        st.download_button(
            "Export Filtered CSV",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name="violations_filtered.csv",
            mime="text/csv",
            disabled=export_df.empty,
        )

    if not filtered:
        st.warning("No events match the active filters.")
        return

    # Pagination
    total_pages = max(1, (len(filtered) + PAGE_SIZE - 1) // PAGE_SIZE)
    page = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1) if total_pages > 1 else 1
    page_rows = filtered[(page - 1) * PAGE_SIZE : page * PAGE_SIZE]

    # Styled HTML table with colored chips & horizontal scroll
    tbody_rows = []
    for r in page_rows:
        tbody_rows.append(
            f"<tr>"
            f"<td><code>{html.escape(r['event_id'])}</code></td>"
            f"<td>{html.escape(r['vehicle_id'])}</td>"
            f"<td>{html.escape(r['registration_number'])}</td>"
            f"<td>{html.escape(r['violation_type'])}</td>"
            f"<td>{html.escape(r['wall_timestamp_str'])} <span style='color:#8B97AB'>({html.escape(r['video_timestamp_str'])})</span></td>"
            f"<td>{status_chip_html(r['verification_status'])}</td>"
            f"</tr>"
        )

    st.markdown(
        f"""
        <div class="ta-table-wrap">
          <table class="ta-table">
            <thead>
              <tr>
                <th>Event ID</th>
                <th>Vehicle ID</th>
                <th>Registration</th>
                <th>Violation</th>
                <th>Timestamp</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {''.join(tbody_rows)}
            </tbody>
          </table>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Row selector for detail panel
    selected_id = st.selectbox(
        "Select event to inspect details",
        options=[r["event_id"] for r in filtered],
        format_func=lambda eid: next(
            f"{x['event_id']} · {x['vehicle_id']} · {x['violation_type']} · {x['registration_number']}"
            for x in filtered
            if x["event_id"] == eid
        ),
    )
    selected = next(r for r in filtered if r["event_id"] == selected_id)

    st.divider()
    st.subheader(f"Event Detail: {selected['event_id']}")
    d1, d2 = st.columns([1.8, 1.2])
    with d1:
        img_path = selected.get("annotated_image_path") or selected.get("original_image_path")
        if img_path and Path(img_path).exists():
            st.image(img_path, caption="Annotated Evidence Frame", use_container_width=True)
        else:
            st.info("Evidence image not found on disk.")
    with d2:
        p_path = selected.get("plate_crop_path")
        if p_path and Path(p_path).exists():
            st.image(p_path, caption="Plate Crop", use_container_width=True)
        else:
            st.info("No plate crop captured.")

        m1, m2 = st.columns(2)
        m1.metric("Confidence", f"{selected['confidence']:.2f}")
        m2.metric("Rider Count", selected["rider_count"])

        st.markdown(f"**Status:** {status_chip_html(selected['verification_status'])}", unsafe_allow_html=True)
        st.write(f"**Vehicle:** {selected['vehicle_id']} ({selected['vehicle_type']})")
        st.write(f"**Violation:** {selected['violation_type']}")
        st.write(f"**Registration:** {selected['registration_number']}")
        st.write(f"**Raw OCR:** {selected['raw_ocr_text'] or 'N/A'} ({selected['ocr_confidence']:.2f})")
        st.write(f"**Camera / Source:** {selected['camera_id']} · {selected['source_video']}")
        st.write(f"**Timestamp:** {selected['wall_timestamp_str']} ({selected['video_timestamp_str']})")


main()
