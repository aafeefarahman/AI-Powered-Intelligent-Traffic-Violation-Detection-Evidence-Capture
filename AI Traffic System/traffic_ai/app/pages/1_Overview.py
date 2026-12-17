"""Overview dashboard: KPI cards and themed Plotly violation analytics."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_theme import (  # noqa: E402
    fetch_overview_stats,
    fetch_violations_dicts,
    render_top_bar,
)

CHART_PALETTE = ["#2DD4BF", "#38BDF8", "#818CF8", "#94A3B8"]
COLOR_MAP = {
    "No Helmet": "#2DD4BF",
    "Triple Riding": "#38BDF8",
}


def _apply_plotly_theme(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#E6EDF3", size=12),
        margin=dict(l=12, r=12, t=36, b=16),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="#252F42")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.06)", zeroline=False, linecolor="#252F42")
    return fig


def main() -> None:
    render_top_bar()
    st.subheader("Overview")

    stats = fetch_overview_stats()
    violations = fetch_violations_dicts()

    st.markdown(
        f"""
        <div class="ta-kpi-grid">
          <div class="ta-kpi"><div class="ta-kpi-label">Vehicles</div><div class="ta-kpi-value">{stats['total_vehicles']}</div></div>
          <div class="ta-kpi"><div class="ta-kpi-label">Motorcycles</div><div class="ta-kpi-value">{stats['motorcycles']}</div></div>
          <div class="ta-kpi"><div class="ta-kpi-label">Unique Tracks</div><div class="ta-kpi-value">{stats['unique_vehicles']}</div></div>
          <div class="ta-kpi accent"><div class="ta-kpi-label">Violations</div><div class="ta-kpi-value">{stats['total_violations']}</div></div>
          <div class="ta-kpi"><div class="ta-kpi-label">No Helmet</div><div class="ta-kpi-value">{stats['no_helmet']}</div></div>
          <div class="ta-kpi"><div class="ta-kpi-label">Triple Riding</div><div class="ta-kpi-value">{stats['triple_riding']}</div></div>
          <div class="ta-kpi accent"><div class="ta-kpi-label">Pending Review</div><div class="ta-kpi-value">{stats['pending_review']}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not violations:
        st.info("No confirmed violation events recorded yet. Upload and process a video in Live Monitor.")
        return

    df = pd.DataFrame(violations)
    col1, col2 = st.columns(2)

    with col1:
        type_counts = (
            df.groupby("violation_type", as_index=False)
            .size()
            .rename(columns={"size": "count"})
        )
        fig_type = px.bar(
            type_counts,
            x="violation_type",
            y="count",
            color="violation_type",
            color_discrete_map=COLOR_MAP,
            color_discrete_sequence=CHART_PALETTE,
            title="Violations by Type",
            labels={"violation_type": "Type", "count": "Events"},
        )
        fig_type.update_layout(showlegend=False, bargap=0.45)
        st.plotly_chart(_apply_plotly_theme(fig_type), use_container_width=True, config={"displayModeBar": False})

    with col2:
        df_time = df.sort_values("video_timestamp_sec").copy()
        df_time["video_sec_bin"] = df_time["video_timestamp_sec"].round(1)
        fig_time = px.scatter(
            df_time,
            x="video_sec_bin",
            y="confidence",
            color="violation_type",
            hover_data=["event_id", "vehicle_id", "registration_number", "source_video"],
            color_discrete_map=COLOR_MAP,
            color_discrete_sequence=CHART_PALETTE,
            title="Violations Over Video Time",
            labels={"video_sec_bin": "Video Time (s)", "confidence": "Confidence"},
        )
        fig_time.update_traces(marker=dict(size=10, line=dict(width=1, color="#0B0F17")))
        st.plotly_chart(_apply_plotly_theme(fig_time), use_container_width=True, config={"displayModeBar": False})

    st.caption("Recent Events")
    recent_df = df[["event_id", "vehicle_id", "registration_number", "violation_type", "video_timestamp_str", "verification_status", "source_video"]].head(10)
    st.dataframe(recent_df, use_container_width=True, hide_index=True)


main()
