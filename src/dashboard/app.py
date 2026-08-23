"""
Situation Intelligence Dashboard — Phase 6.

A single-page command-center style dashboard for AI-024, styled with the
same dark-navy + amber palette as the portfolio site. Pulls live data from
all Phase 1-5 tables via data_loader.py.

Run with: streamlit run app.py
"""
import os
import sys

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from data_loader import (
    load_events_with_severity, load_resource_units, load_hospitals,
    load_allocations, load_hospital_recommendations, load_predictions,
    load_nlp_predictions, get_summary_kpis,
)

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "command_center"))
from command_center_db import (
    send_broadcast, send_agency_message, manual_assign_unit,
    get_incident_timeline, get_decision_history, AGENCIES, BROADCAST_CHANNELS,
)

# ============================================================
# PAGE CONFIG + THEME
# ============================================================

st.set_page_config(
    page_title="AI-024 | Disaster Intelligence Command Center",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVY = "#0a0e1a"
NAVY_LIGHT = "#131a2e"
NAVY_CARD = "#161d33"
AMBER = "#f5a623"
AMBER_DIM = "#c98a1e"
TEXT_LIGHT = "#e8eaf0"
TEXT_MUTED = "#8a91a8"
RED = "#e04b4b"
GREEN = "#4bc98a"
BLUE = "#4b9ce0"

SEVERITY_COLOR_SCALE = [[0, "#4bc98a"], [0.5, "#f5a623"], [1, "#e04b4b"]]

CUSTOM_CSS = f"""
<style>
    .stApp {{
        background-color: {NAVY};
        color: {TEXT_LIGHT};
    }}
    section[data-testid="stSidebar"] {{
        background-color: {NAVY_LIGHT};
        border-right: 1px solid #2a3350;
    }}
    h1, h2, h3 {{
        color: {TEXT_LIGHT} !important;
        font-family: 'Inter', -apple-system, sans-serif;
    }}
    .command-header {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 1.2rem 1.5rem;
        background: linear-gradient(135deg, {NAVY_CARD} 0%, {NAVY_LIGHT} 100%);
        border: 1px solid #2a3350;
        border-radius: 12px;
        margin-bottom: 1.2rem;
    }}
    .command-title {{
        font-size: 1.6rem;
        font-weight: 700;
        color: {AMBER};
        letter-spacing: 0.5px;
        margin: 0;
    }}
    .command-subtitle {{
        color: {TEXT_MUTED};
        font-size: 0.85rem;
        margin: 0;
    }}
    .live-badge {{
        background: rgba(75, 201, 138, 0.15);
        color: {GREEN};
        border: 1px solid {GREEN};
        padding: 4px 14px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 1px;
    }}
    .kpi-card {{
        background: {NAVY_CARD};
        border: 1px solid #2a3350;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        text-align: left;
        transition: border-color 0.2s;
    }}
    .kpi-card:hover {{
        border-color: {AMBER_DIM};
    }}
    .kpi-value {{
        font-size: 2rem;
        font-weight: 800;
        color: {TEXT_LIGHT};
        line-height: 1.1;
    }}
    .kpi-label {{
        color: {TEXT_MUTED};
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-top: 4px;
    }}
    .kpi-accent-amber {{ color: {AMBER} !important; }}
    .kpi-accent-red {{ color: {RED} !important; }}
    .kpi-accent-green {{ color: {GREEN} !important; }}
    .section-label {{
        color: {AMBER};
        font-size: 0.8rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        border-bottom: 2px solid {AMBER_DIM};
        padding-bottom: 6px;
        margin-bottom: 12px;
        margin-top: 8px;
        display: inline-block;
    }}
    .severity-pill {{
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 700;
        display: inline-block;
    }}
    div[data-testid="stDataFrame"] {{
        border: 1px solid #2a3350;
        border-radius: 8px;
    }}
    .stTabs [data-baseweb="tab-list"] {{
        gap: 4px;
    }}
    .stTabs [data-baseweb="tab"] {{
        background-color: {NAVY_CARD};
        border-radius: 8px 8px 0 0;
        color: {TEXT_MUTED};
        padding: 8px 20px;
    }}
    .stTabs [aria-selected="true"] {{
        background-color: {NAVY_CARD};
        color: {AMBER} !important;
        border-bottom: 2px solid {AMBER};
    }}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    paper_bgcolor=NAVY_CARD,
    plot_bgcolor=NAVY_CARD,
    font=dict(color=TEXT_LIGHT, family="Inter, sans-serif"),
    margin=dict(l=20, r=20, t=40, b=20),
)


def kpi_card(label, value, accent="", suffix=""):
    accent_class = f"kpi-accent-{accent}" if accent else ""
    st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value {accent_class}">{value}{suffix}</div>
            <div class="kpi-label">{label}</div>
        </div>
    """, unsafe_allow_html=True)


def section_label(text):
    st.markdown(f'<div class="section-label">{text}</div>', unsafe_allow_html=True)


# ============================================================
# LOAD DATA (cached)
# ============================================================

@st.cache_data(ttl=30)
def get_data():
    return {
        "events": load_events_with_severity(),
        "units": load_resource_units(),
        "hospitals": load_hospitals(),
        "allocations": load_allocations(),
        "hospital_recs": load_hospital_recommendations(),
        "predictions": load_predictions(),
        "nlp": load_nlp_predictions(),
        "kpis": get_summary_kpis(),
    }


data = get_data()
events = data["events"]
units = data["units"]
hospitals = data["hospitals"]
allocations = data["allocations"]
hospital_recs = data["hospital_recs"]
predictions = data["predictions"]
kpis = data["kpis"]

# ============================================================
# HEADER
# ============================================================

col_title, col_badge = st.columns([5, 1])
with col_title:
    st.markdown(f"""
        <div class="command-header">
            <div>
                <p class="command-title">🛰️ AI-024 DISASTER INTELLIGENCE COMMAND CENTER</p>
                <p class="command-subtitle">Autonomous Emergency Response Platform — National Situation Overview</p>
            </div>
            <div class="live-badge">● LIVE</div>
        </div>
    """, unsafe_allow_html=True)

# ============================================================
# KPI ROW
# ============================================================

k1, k2, k3, k4, k5, k6 = st.columns(6)
with k1:
    kpi_card("Active Events", kpis["total_events"])
with k2:
    kpi_card("Critical Severity", kpis["critical_events"], accent="red")
with k3:
    kpi_card("Avg Severity", f"{kpis['avg_severity']:.2f}", accent="amber")
with k4:
    kpi_card("Units Available", f"{kpis['available_units']}/{kpis['total_units']}", accent="green")
with k5:
    kpi_card("Hospitals Overwhelmed", kpis["hospitals_overwhelmed"], accent="red")
with k6:
    kpi_card("Near Capacity", kpis["hospitals_near_capacity"], accent="amber")

st.markdown("<br>", unsafe_allow_html=True)

# ============================================================
# MAIN TABS
# ============================================================

tab_map, tab_incidents, tab_resources, tab_hospitals, tab_predictions, tab_command = st.tabs([
    "🗺️  National Map", "🚨  Live Incidents", "🚑  Resources", "🏥  Hospitals",
    "📈  Predictions", "🎖️  Command Center"
])

# ------------------------------------------------------------
# TAB 1: NATIONAL DISASTER MAP
# ------------------------------------------------------------
with tab_map:
    col_map, col_side = st.columns([3, 1])

    with col_map:
        section_label("National Risk Map")

        m = folium.Map(
            location=[30.3753, 69.3451],  # Pakistan centroid
            zoom_start=5,
            tiles="CartoDB dark_matter",
        )

        for _, row in events.iterrows():
            if pd.isna(row.get("lat")) or pd.isna(row.get("lon")):
                continue
            sev = row.get("severity_score") or 0.3
            color = "#e04b4b" if sev >= 0.7 else ("#f5a623" if sev >= 0.4 else "#4bc98a")
            radius = 8 + (sev * 15)

            popup_html = f"""
                <div style='font-family: sans-serif; min-width: 180px;'>
                    <b style='color:#f5a623;'>{row['disaster_type'].upper()}</b><br>
                    <b>{row['location_name']}</b><br>
                    Severity: {sev:.2f}<br>
                    Population Impact: {row.get('population_impact', 'N/A')}<br>
                    Event ID: {row['event_id']}
                </div>
            """
            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=radius,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.6,
                weight=2,
                popup=folium.Popup(popup_html, max_width=250),
            ).add_to(m)

        # resource unit markers (small, muted)
        for _, unit in units[units["status"] == "available"].iterrows():
            folium.CircleMarker(
                location=[unit["lat"], unit["lon"]],
                radius=2,
                color="#4b9ce0",
                fill=True,
                fill_opacity=0.4,
                weight=0,
            ).add_to(m)

        st_folium(m, width=1050, height=520, returned_objects=[])

    with col_side:
        section_label("Legend")
        st.markdown(f"""
            <div style="line-height:2.2;">
                <span style="color:{RED};">●</span> Critical (≥0.7)<br>
                <span style="color:{AMBER};">●</span> Moderate (0.4-0.7)<br>
                <span style="color:{GREEN};">●</span> Low (&lt;0.4)<br>
                <span style="color:{BLUE};">●</span> Available Unit
            </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        section_label("By Province")
        if "province" in events.columns:
            prov_counts = events["province"].value_counts()
            fig = px.bar(
                x=prov_counts.values, y=prov_counts.index, orientation="h",
                color=prov_counts.values, color_continuous_scale=["#4bc98a", "#f5a623", "#e04b4b"],
            )
            fig.update_layout(**PLOTLY_LAYOUT, height=280, showlegend=False,
                               coloraxis_showscale=False, xaxis_title="", yaxis_title="")
            st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------
# TAB 2: LIVE INCIDENT FEED
# ------------------------------------------------------------
with tab_incidents:
    section_label("Live Incident Feed")

    col_f1, col_f2 = st.columns([1, 1])
    with col_f1:
        type_filter = st.multiselect(
            "Filter by disaster type", options=sorted(events["disaster_type"].unique()),
            default=None, placeholder="All types",
        )
    with col_f2:
        min_severity = st.slider("Minimum severity", 0.0, 1.0, 0.0, 0.05)

    filtered = events.copy()
    if type_filter:
        filtered = filtered[filtered["disaster_type"].isin(type_filter)]
    filtered = filtered[filtered["severity_score"].fillna(0) >= min_severity]

    display_cols = ["event_id", "disaster_type", "location_name", "province",
                     "severity_score", "population_impact", "confidence_score"]
    display_cols = [c for c in display_cols if c in filtered.columns]

    st.dataframe(
        filtered[display_cols].sort_values("severity_score", ascending=False),
        use_container_width=True, height=400,
    )

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        section_label("Events by Disaster Type")
        type_counts = events["disaster_type"].value_counts()
        fig = px.pie(values=type_counts.values, names=type_counts.index, hole=0.5,
                     color_discrete_sequence=px.colors.sequential.Oranges_r)
        fig.update_layout(**PLOTLY_LAYOUT, height=320)
        st.plotly_chart(fig, use_container_width=True)

    with col_c2:
        section_label("Severity Distribution")
        fig = px.histogram(events, x="severity_score", nbins=15,
                            color_discrete_sequence=[AMBER])
        fig.update_layout(**PLOTLY_LAYOUT, height=320, xaxis_title="Severity Score", yaxis_title="Count")
        st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------
# TAB 3: RESOURCE AVAILABILITY
# ------------------------------------------------------------
with tab_resources:
    section_label("Resource Fleet Status")

    col_r1, col_r2 = st.columns(2)
    with col_r1:
        status_counts = units["status"].value_counts()
        colors_map = {"available": GREEN, "deployed": AMBER, "maintenance": TEXT_MUTED}
        fig = go.Figure(data=[go.Pie(
            labels=status_counts.index, values=status_counts.values, hole=0.55,
            marker=dict(colors=[colors_map.get(s, BLUE) for s in status_counts.index]),
        )])
        fig.update_layout(**PLOTLY_LAYOUT, height=320, title="Fleet Status")
        st.plotly_chart(fig, use_container_width=True)

    with col_r2:
        by_type = units.groupby(["unit_type", "status"]).size().reset_index(name="count")
        fig = px.bar(by_type, x="unit_type", y="count", color="status", barmode="stack",
                     color_discrete_map={"available": GREEN, "deployed": AMBER, "maintenance": TEXT_MUTED})
        fig.update_layout(**PLOTLY_LAYOUT, height=320, xaxis_title="", yaxis_title="Units")
        st.plotly_chart(fig, use_container_width=True)

    section_label("Fleet by City")
    city_type = units.groupby(["home_city", "unit_type"]).size().reset_index(name="count")
    fig = px.bar(city_type, x="home_city", y="count", color="unit_type", barmode="stack",
                 color_discrete_sequence=px.colors.sequential.Oranges)
    fig.update_layout(**PLOTLY_LAYOUT, height=350, xaxis_title="", yaxis_title="Units")
    st.plotly_chart(fig, use_container_width=True)

    if len(allocations):
        section_label("Live Allocations")
        st.dataframe(allocations[["event_id", "unit_id", "unit_type", "distance_km",
                                   "eta_minutes", "utility_score"]].sort_values("utility_score", ascending=False),
                     use_container_width=True, height=300)

# ------------------------------------------------------------
# TAB 4: HOSPITAL STATUS
# ------------------------------------------------------------
with tab_hospitals:
    section_label("Medical Facility Status")

    col_h1, col_h2 = st.columns(2)
    with col_h1:
        status_counts = hospitals["status"].value_counts()
        colors_map = {"operational": GREEN, "near_capacity": AMBER, "overwhelmed": RED}
        fig = go.Figure(data=[go.Pie(
            labels=status_counts.index, values=status_counts.values, hole=0.55,
            marker=dict(colors=[colors_map.get(s, BLUE) for s in status_counts.index]),
        )])
        fig.update_layout(**PLOTLY_LAYOUT, height=300, title="Hospital Status")
        st.plotly_chart(fig, use_container_width=True)

    with col_h2:
        by_city = hospitals.groupby("city").agg(
            total_beds=("total_beds", "sum"), avg_occupancy=("occupancy_pct", "mean")
        ).reset_index()
        fig = px.bar(by_city, x="city", y="total_beds", color="avg_occupancy",
                     color_continuous_scale=SEVERITY_COLOR_SCALE)
        fig.update_layout(**PLOTLY_LAYOUT, height=300, xaxis_title="", yaxis_title="Total Beds")
        st.plotly_chart(fig, use_container_width=True)

    section_label("Hospital Directory")
    hosp_display = hospitals[["name", "city", "total_beds", "icu_beds", "occupied_beds",
                               "occupancy_pct", "status"]].sort_values("occupancy_pct", ascending=False)
    st.dataframe(hosp_display, use_container_width=True, height=350)

    if len(hospital_recs):
        section_label("Top Hospital Recommendations (per event)")
        st.dataframe(
            hospital_recs[["event_id", "hospital_name", "distance_km", "eta_minutes",
                            "utility_score", "rank"]].sort_values(["event_id", "rank"]),
            use_container_width=True, height=300,
        )

# ------------------------------------------------------------
# TAB 5: PREDICTIONS (Phase 5)
# ------------------------------------------------------------
with tab_predictions:
    section_label("Heuristic Risk Predictions")

    if len(predictions) == 0:
        st.info("No predictions found. Run Phase 5's heuristic_predictions.py to populate this panel.")
    else:
        pred_types = predictions["prediction_type"].unique() if "prediction_type" in predictions.columns else []
        selected_type = st.selectbox("Prediction category", options=pred_types) if len(pred_types) else None

        if selected_type is not None:
            subset = predictions[predictions["prediction_type"] == selected_type]
            st.dataframe(subset, use_container_width=True, height=400)

# ------------------------------------------------------------
# TAB 6: COMMAND CENTER
# ------------------------------------------------------------
with tab_command:
    section_label("Incident Command Center")

    if len(events) == 0:
        st.info("No events available.")
    else:
        event_options = events.apply(
            lambda r: f"{r['event_id']} — {r['disaster_type']} in {r['location_name']} "
                      f"(severity {r['severity_score']:.2f})" if pd.notna(r['severity_score']) else
                      f"{r['event_id']} — {r['disaster_type']} in {r['location_name']}",
            axis=1
        ).tolist()
        event_id_map = dict(zip(event_options, events["event_id"]))

        selected_label = st.selectbox("Select incident", options=event_options)
        selected_event_id = event_id_map[selected_label]

        col_left, col_right = st.columns([3, 2])

        # ---------------- INCIDENT TIMELINE ----------------
        with col_left:
            section_label("Incident Timeline")
            timeline = get_incident_timeline(selected_event_id)

            if not timeline:
                st.caption("No timeline events yet.")
            else:
                type_icons = {
                    "event_detected": "🔴", "severity_assessed": "📊",
                    "resources_allocated": "🚑", "manual_assignment": "✋",
                    "broadcast": "📢", "agency_message": "🏛️",
                }
                for t in timeline:
                    icon = type_icons.get(t["type"], "•")
                    ts = t["timestamp"].strftime("%Y-%m-%d %H:%M") if hasattr(t["timestamp"], "strftime") else str(t["timestamp"])
                    st.markdown(f"""
                        <div style="border-left: 2px solid {AMBER_DIM}; padding-left: 14px; margin-bottom: 14px;">
                            <div style="color:{TEXT_MUTED}; font-size:0.75rem;">{ts}</div>
                            <div style="color:{TEXT_LIGHT};">{icon} <b>{t['actor']}</b> — {t['description']}</div>
                        </div>
                    """, unsafe_allow_html=True)

        # ---------------- ACTIONS PANEL ----------------
        with col_right:
            section_label("Actions")

            with st.expander("📢 Send Emergency Broadcast", expanded=False):
                broadcast_msg = st.text_area("Message", key="broadcast_msg",
                                              placeholder="e.g. Residents advised to evacuate low-lying areas immediately.")
                broadcast_channel = st.selectbox("Channel", options=BROADCAST_CHANNELS, key="broadcast_channel")
                if st.button("Send Broadcast", key="send_broadcast_btn"):
                    if broadcast_msg.strip():
                        send_broadcast(selected_event_id, broadcast_msg, broadcast_channel)
                        st.success("Broadcast sent and logged.")
                        st.cache_data.clear()
                        st.rerun()
                    else:
                        st.warning("Message can't be empty.")

            with st.expander("🏛️ Inter-Agency Message", expanded=False):
                agency = st.selectbox("Agency", options=AGENCIES, key="agency_select")
                agency_msg = st.text_area("Message", key="agency_msg",
                                           placeholder="e.g. Requesting additional rescue boats.")
                if st.button("Send Message", key="send_agency_btn"):
                    if agency_msg.strip():
                        send_agency_message(selected_event_id, agency, agency_msg)
                        st.success("Message logged.")
                        st.cache_data.clear()
                        st.rerun()
                    else:
                        st.warning("Message can't be empty.")

            with st.expander("✋ Manual Resource Assignment", expanded=False):
                available_unit_ids = units[units["status"] == "available"]["unit_id"].tolist()
                if available_unit_ids:
                    manual_unit = st.selectbox("Unit ID", options=available_unit_ids, key="manual_unit_select")
                    manual_note = st.text_input("Note (optional)", key="manual_note")
                    if st.button("Assign Unit", key="manual_assign_btn"):
                        result = manual_assign_unit(selected_event_id, manual_unit, note=manual_note)
                        if "error" in result:
                            st.error(result["error"])
                        else:
                            st.success(f"Unit {manual_unit} assigned.")
                            st.cache_data.clear()
                            st.rerun()
                else:
                    st.caption("No available units to assign.")

        st.markdown("<br>", unsafe_allow_html=True)
        section_label("Decision History (All Events)")
        history = get_decision_history(limit=50)
        if history:
            history_df = pd.DataFrame(history)
            st.dataframe(
                history_df[["logged_at", "event_id", "action_type", "actor", "description"]],
                use_container_width=True, height=300,
            )
        else:
            st.caption("No decisions logged yet.")

st.markdown("<br><div style='text-align:center; color:#4a5170; font-size:0.75rem;'>"
            "AI-024 Autonomous Emergency Response & Disaster Intelligence Platform — Ezitech Case Study"
            "</div>", unsafe_allow_html=True)