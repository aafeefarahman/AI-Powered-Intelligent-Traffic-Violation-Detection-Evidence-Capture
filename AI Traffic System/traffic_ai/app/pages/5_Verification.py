"""Human Verification: fail-closed password gate and persisted reviewer decisions."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_theme import fetch_violations_dicts, render_top_bar, status_chip_html  # noqa: E402
from core.auth import is_reviewer_gate_configured, verify_reviewer_password  # noqa: E402
from db.crud import record_verification  # noqa: E402
from db.database import get_db_session  # noqa: E402


def main() -> None:
    render_top_bar()
    st.subheader("Verification")

    # Fail-closed gate: refuse access whenever REVIEWER_PASSWORD is unset/empty
    if not is_reviewer_gate_configured():
        st.error(
            "Access refused: REVIEWER_PASSWORD is not configured in .env. "
            "Set REVIEWER_PASSWORD in traffic_ai/.env and restart the server."
        )
        st.stop()

    if not st.session_state.get("reviewer_authenticated"):
        with st.form("reviewer_login_form"):
            pwd = st.text_input("Reviewer Password", type="password")
            submitted = st.form_submit_button("Unlock Verification")
        if submitted:
            if verify_reviewer_password(pwd):
                st.session_state["reviewer_authenticated"] = True
                st.rerun()
            else:
                st.error("Invalid reviewer password.")
        st.stop()

    top_l, top_r = st.columns([4, 1])
    with top_l:
        st.caption("Human-in-the-loop review required before any violation is finalized.")
    with top_r:
        if st.button("Lock Session"):
            st.session_state["reviewer_authenticated"] = False
            st.rerun()

    rows = fetch_violations_dicts()
    if not rows:
        st.info("No violation events in the database to verify.")
        return

    only_pending = st.checkbox("Show Pending Review only", value=False)
    view_rows = [r for r in rows if r["verification_status"] == "Pending Review"] if only_pending else rows
    if not view_rows:
        st.success("All violation events have been reviewed.")
        return

    selected_id = st.selectbox(
        "Select Event",
        options=[r["event_id"] for r in view_rows],
        format_func=lambda eid: next(
            f"{x['event_id']} · {x['violation_type']} · {x['registration_number']} · [{x['verification_status']}]"
            for x in view_rows
            if x["event_id"] == eid
        ),
    )
    ev = next(r for r in view_rows if r["event_id"] == selected_id)

    c_img, c_form = st.columns([1.4, 1.2])
    with c_img:
        img = ev.get("annotated_image_path") or ev.get("original_image_path")
        if img and Path(img).exists():
            st.image(img, caption="Evidence Frame", use_container_width=True)
        p_img = ev.get("plate_crop_path")
        if p_img and Path(p_img).exists():
            st.image(p_img, caption=f"Plate Crop (OCR: {ev['registration_number']}, raw: {ev['raw_ocr_text'] or 'N/A'})", use_container_width=True)
        else:
            st.info(f"No plate crop captured. Registration: {ev['registration_number']}")

    with c_form:
        st.markdown(
            f"**Status:** {status_chip_html(ev['verification_status'])} &nbsp; "
            f"**Confidence:** `{ev['confidence']:.2f}` &nbsp; "
            f"**Riders:** `{ev['rider_count']}`",
            unsafe_allow_html=True,
        )
        with st.form(f"verify_form_{ev['event_id']}"):
            decision = st.radio(
                "Decision",
                options=["Approved", "Rejected", "Plate Unreadable"],
                horizontal=True,
            )
            corrected_reg = st.text_input(
                "Corrected Registration (optional)",
                value="" if ev["registration_number"] == "Not Recognized" else ev["registration_number"],
            )
            reviewer_name = st.text_input("Reviewer Name", value="reviewer")
            notes = st.text_area("Notes", placeholder="Visual confirmation or reason for rejection...")
            save_btn = st.form_submit_button("Save Verification")

        if save_btn:
            try:
                with get_db_session() as session:
                    record_verification(
                        session=session,
                        event_id=ev["event_id"],
                        decision=decision,
                        reviewer_name=reviewer_name.strip() or "reviewer",
                        notes=notes.strip() or None,
                        corrected_registration=corrected_reg.strip() or None,
                    )
                st.cache_data.clear()
                st.success(f"Saved decision '{decision}' for {ev['event_id']} to database.")
                st.rerun()
            except Exception as exc:
                st.error(f"Failed to save verification: {exc}")

        if ev.get("verifications"):
            st.caption("Verification History")
            for v in ev["verifications"]:
                st.write(f"- **{v['decision']}** by `{v['reviewer']}` at `{v['verified_at']}` — {v['notes'] or 'No notes'}")


main()
