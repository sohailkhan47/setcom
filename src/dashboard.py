from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from config import SCENARIOS
from experiments import generate_mobility_trace, run_experiment


st.set_page_config(page_title="Secure SatCom Simulator", layout="wide")

st.title("Secure Satellite Communication Architecture")
st.caption(
    "PQC + BB84/QKD comparison with time-stepped LEO latitude, longitude, elevation, range and Doppler modelling"
)

scenario_options = ["all"] + list(SCENARIOS.keys())

col1, col2, col3 = st.columns(3)
scenario_name = col1.selectbox("Scenario", scenario_options, index=0)
runs = col2.slider("Runs", min_value=5, max_value=100, value=20, step=5)
seed = col3.number_input("Seed", min_value=1, max_value=9999, value=42)

mobility_scenario_name = scenario_name if scenario_name != "all" else "baseline"
mobility_scenario = SCENARIOS[mobility_scenario_name]

st.info(
    "LEO satellites are not static in this version. The simulator updates satellite latitude, longitude, elevation, range, radial velocity and Doppler at each time step."
)

# ------------------------------------------------------------------
# Mobility / longitude-latitude section
# ------------------------------------------------------------------
st.subheader("LEO Satellite Mobility: Latitude / Longitude Ground Track")

trace_df = generate_mobility_trace(mobility_scenario, seed=seed)
node_df = trace_df[(trace_df["record_type"] == "node") & (trace_df["kind"] == "sat")].copy()
link_df = trace_df[trace_df["record_type"] == "link"].copy()

sat_options = sorted(node_df["node"].dropna().unique().tolist())
selected_sat = st.selectbox("Satellite for detailed time-series", sat_options, index=0)
selected_gs = st.selectbox(
    "Ground station for detailed link plots",
    sorted(link_df["ground_station"].dropna().unique().tolist()),
    index=0,
)

fig_ground_track = px.line_geo(
    node_df,
    lat="latitude_deg",
    lon="longitude_deg",
    color="node",
    line_group="node",
    hover_data=["time_s", "altitude_km", "plane_id", "sat_index_in_plane"],
    title=f"Satellite Ground Tracks: {mobility_scenario_name}",
)
fig_ground_track.update_geos(projection_type="natural earth", showland=True, showcountries=True)
fig_ground_track.update_layout(template="plotly_dark", height=580, margin=dict(t=60, b=20, l=20, r=20))
st.plotly_chart(fig_ground_track, use_container_width=True)

sat_ts = node_df[node_df["node"] == selected_sat].copy()

mob_col1, mob_col2 = st.columns(2)
with mob_col1:
    fig_lat = px.line(
        sat_ts,
        x="time_s",
        y="latitude_deg",
        markers=True,
        title=f"{selected_sat} Latitude Over Time",
    )
    fig_lat.update_layout(template="plotly_dark", xaxis_title="Time (s)", yaxis_title="Latitude (deg)")
    st.plotly_chart(fig_lat, use_container_width=True)

with mob_col2:
    fig_lon = px.line(
        sat_ts,
        x="time_s",
        y="longitude_deg",
        markers=True,
        title=f"{selected_sat} Longitude Over Time",
    )
    fig_lon.update_layout(template="plotly_dark", xaxis_title="Time (s)", yaxis_title="Longitude (deg)")
    st.plotly_chart(fig_lon, use_container_width=True)

# ------------------------------------------------------------------
# Link physics time-series
# ------------------------------------------------------------------
st.subheader("Ground-to-Satellite Link Physics Over Time")

selected_link_df = link_df[
    (link_df["satellite"] == selected_sat) & (link_df["ground_station"] == selected_gs)
].copy()

if selected_link_df.empty:
    st.warning(
        f"{selected_sat} is not one of the dynamically selected links for {selected_gs} during this pass. "
        "Choose another satellite or ground station."
    )
else:
    link_col1, link_col2 = st.columns(2)

    with link_col1:
        fig_doppler = px.line(
            selected_link_df,
            x="time_s",
            y="signed_doppler_hz",
            markers=True,
            title=f"Signed Doppler: {selected_gs} ↔ {selected_sat}",
        )
        fig_doppler.update_layout(template="plotly_dark", xaxis_title="Time (s)", yaxis_title="Signed Doppler (Hz)")
        st.plotly_chart(fig_doppler, use_container_width=True)

    with link_col2:
        fig_elevation = px.line(
            selected_link_df,
            x="time_s",
            y="elevation_deg",
            markers=True,
            title=f"Elevation Angle: {selected_gs} ↔ {selected_sat}",
        )
        fig_elevation.update_layout(template="plotly_dark", xaxis_title="Time (s)", yaxis_title="Elevation (deg)")
        st.plotly_chart(fig_elevation, use_container_width=True)

    link_col3, link_col4 = st.columns(2)

    with link_col3:
        fig_range = px.line(
            selected_link_df,
            x="time_s",
            y="range_km",
            markers=True,
            title=f"Range: {selected_gs} ↔ {selected_sat}",
        )
        fig_range.update_layout(template="plotly_dark", xaxis_title="Time (s)", yaxis_title="Range (km)")
        st.plotly_chart(fig_range, use_container_width=True)

    with link_col4:
        fig_latency_link = px.line(
            selected_link_df,
            x="time_s",
            y="latency_ms",
            markers=True,
            title=f"Propagation Latency: {selected_gs} ↔ {selected_sat}",
        )
        fig_latency_link.update_layout(template="plotly_dark", xaxis_title="Time (s)", yaxis_title="Latency (ms)")
        st.plotly_chart(fig_latency_link, use_container_width=True)

st.subheader("Mobility Trace Table")
st.dataframe(trace_df, use_container_width=True)

mobility_csv = trace_df.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download Mobility Trace CSV",
    mobility_csv,
    file_name=f"mobility_trace_{mobility_scenario_name}.csv",
    mime="text/csv",
)

# ------------------------------------------------------------------
# Scheme-level experiment comparison
# ------------------------------------------------------------------
if st.button("Run Communication Scheme Simulation"):
    frames = []
    selected_scenarios = list(SCENARIOS.keys()) if scenario_name == "all" else [scenario_name]

    for idx, sc_name in enumerate(selected_scenarios):
        df_sc = run_experiment(SCENARIOS[sc_name], runs=runs, seed=seed + idx * 1000)
        frames.append(df_sc)

    df = pd.concat(frames, ignore_index=True)

    st.subheader("Raw Communication Results")
    st.dataframe(df, use_container_width=True)

    summary = (
        df.groupby(["scenario", "scheme"], as_index=False)
        .agg(
            latency_ms=("session_latency_ms", "mean"),
            throughput_mbps=("secure_throughput_mbps", "mean"),
            key_rate_bps=("key_rate_bps", "mean"),
            security_score=("security_score", "mean"),
            qber=("qber", "mean"),
            attack_detection_rate=("detected_attack", "mean"),
            effective_doppler_hz=("effective_doppler_hz", "mean"),
            peak_doppler_hz=("path_doppler_hz_peak", "mean"),
            signed_doppler_hz=("path_signed_doppler_hz_total", "mean"),
            avg_radial_velocity_mps=("path_avg_radial_velocity_mps", "mean"),
            avg_elevation_deg=("path_avg_elevation_deg", "mean"),
            visibility_ratio=("path_visibility_ratio", "mean"),
            composite_score=("composite_score", "mean"),
        )
    )

    summary["scheme_label"] = summary["scheme"].replace(
        {
            "Hybrid PQC+QKD": "Hybrid",
            "QKD-only (BB84)": "QKD",
            "PQC-only": "PQC",
        }
    )

    st.subheader("Average by Scenario and Scheme")
    st.dataframe(summary, use_container_width=True)

    st.subheader("Scenario-Wide Performance Comparison")

    fig_latency = px.bar(
        summary,
        x="scenario",
        y="latency_ms",
        color="scheme_label",
        barmode="group",
        text="latency_ms",
        title="Latency Across Scenarios",
    )
    fig_latency.update_traces(texttemplate="%{text:.2f}", textposition="outside", cliponaxis=False)
    fig_latency.update_layout(template="plotly_dark", xaxis_title="Scenario", yaxis_title="Latency (ms)")
    st.plotly_chart(fig_latency, use_container_width=True)

    fig_throughput = px.bar(
        summary,
        x="scenario",
        y="throughput_mbps",
        color="scheme_label",
        barmode="group",
        text="throughput_mbps",
        title="Throughput Across Scenarios",
    )
    fig_throughput.update_traces(texttemplate="%{text:.2f}", textposition="outside", cliponaxis=False)
    fig_throughput.update_layout(template="plotly_dark", xaxis_title="Scenario", yaxis_title="Throughput (Mbps)")
    st.plotly_chart(fig_throughput, use_container_width=True)

    fig_keyrate = px.bar(
        summary,
        x="scenario",
        y="key_rate_bps",
        color="scheme_label",
        barmode="group",
        text="key_rate_bps",
        title="Key Rate Across Scenarios",
    )
    fig_keyrate.update_traces(texttemplate="%{text:.0f}", textposition="outside", cliponaxis=False)
    fig_keyrate.update_layout(template="plotly_dark", xaxis_title="Scenario", yaxis_title="Key Rate (bps)")
    st.plotly_chart(fig_keyrate, use_container_width=True)

    fig_security = px.bar(
        summary,
        x="scenario",
        y="security_score",
        color="scheme_label",
        barmode="group",
        text="security_score",
        title="Security Score Across Scenarios",
    )
    fig_security.update_traces(texttemplate="%{text:.2f}", textposition="outside", cliponaxis=False)
    fig_security.update_layout(template="plotly_dark", xaxis_title="Scenario", yaxis_title="Security Score")
    st.plotly_chart(fig_security, use_container_width=True)

    st.subheader("Scenario-Wide Orbital / Doppler Comparison")

    dop_col1, dop_col2 = st.columns(2)
    with dop_col1:
        fig_eff_doppler = px.bar(
            summary,
            x="scenario",
            y="effective_doppler_hz",
            color="scheme_label",
            barmode="group",
            text="effective_doppler_hz",
            title="Effective Doppler Across Scenarios",
        )
        fig_eff_doppler.update_traces(texttemplate="%{text:.0f}", textposition="outside", cliponaxis=False)
        fig_eff_doppler.update_layout(template="plotly_dark", xaxis_title="Scenario", yaxis_title="Effective Doppler (Hz)")
        st.plotly_chart(fig_eff_doppler, use_container_width=True)

    with dop_col2:
        fig_signed_doppler = px.bar(
            summary,
            x="scenario",
            y="signed_doppler_hz",
            color="scheme_label",
            barmode="group",
            text="signed_doppler_hz",
            title="Signed Path Doppler Across Scenarios",
        )
        fig_signed_doppler.update_traces(texttemplate="%{text:.0f}", textposition="outside", cliponaxis=False)
        fig_signed_doppler.update_layout(template="plotly_dark", xaxis_title="Scenario", yaxis_title="Signed Doppler (Hz)")
        st.plotly_chart(fig_signed_doppler, use_container_width=True)

    dop_col3, dop_col4 = st.columns(2)
    with dop_col3:
        fig_elev = px.bar(
            summary,
            x="scenario",
            y="avg_elevation_deg",
            color="scheme_label",
            barmode="group",
            text="avg_elevation_deg",
            title="Average Elevation Angle Across Scenarios",
        )
        fig_elev.update_traces(texttemplate="%{text:.2f}", textposition="outside", cliponaxis=False)
        fig_elev.update_layout(template="plotly_dark", xaxis_title="Scenario", yaxis_title="Elevation (deg)")
        st.plotly_chart(fig_elev, use_container_width=True)

    with dop_col4:
        fig_visibility = px.bar(
            summary,
            x="scenario",
            y="visibility_ratio",
            color="scheme_label",
            barmode="group",
            text="visibility_ratio",
            title="Path Visibility Ratio Across Scenarios",
        )
        fig_visibility.update_traces(texttemplate="%{text:.2f}", textposition="outside", cliponaxis=False)
        fig_visibility.update_layout(template="plotly_dark", xaxis_title="Scenario", yaxis_title="Visibility Ratio")
        st.plotly_chart(fig_visibility, use_container_width=True)

    st.subheader("Doppler Relationship Plots")
    qkd_df = df[df["scheme"] != "PQC-only"].copy()

    rel_col1, rel_col2 = st.columns(2)
    with rel_col1:
        fig_qber_doppler = px.scatter(
            qkd_df,
            x="effective_doppler_hz",
            y="qber",
            color="scenario",
            symbol="scheme",
            hover_data=["time_s", "path", "path_avg_elevation_deg", "path_visibility_ratio"],
            title="QBER vs Effective Doppler",
        )
        fig_qber_doppler.update_layout(template="plotly_dark", xaxis_title="Effective Doppler (Hz)", yaxis_title="QBER")
        st.plotly_chart(fig_qber_doppler, use_container_width=True)

    with rel_col2:
        fig_keyrate_doppler = px.scatter(
            qkd_df,
            x="effective_doppler_hz",
            y="key_rate_bps",
            color="scenario",
            symbol="scheme",
            hover_data=["time_s", "path", "path_avg_elevation_deg", "path_visibility_ratio"],
            title="Key Rate vs Effective Doppler",
        )
        fig_keyrate_doppler.update_layout(template="plotly_dark", xaxis_title="Effective Doppler (Hz)", yaxis_title="Key Rate (bps)")
        st.plotly_chart(fig_keyrate_doppler, use_container_width=True)

    st.subheader("Path Position Samples Used by Communication Simulation")
    position_cols = [
        "scenario",
        "run",
        "time_s",
        "source",
        "source_latitude_deg",
        "source_longitude_deg",
        "destination",
        "destination_latitude_deg",
        "destination_longitude_deg",
        "first_satellite",
        "first_satellite_latitude_deg",
        "first_satellite_longitude_deg",
        "path_avg_elevation_deg",
        "effective_doppler_hz",
        "path",
    ]
    st.dataframe(df[position_cols].drop_duplicates(), use_container_width=True)

    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Communication Results CSV",
        csv,
        file_name="secure_satcom_results.csv",
        mime="text/csv",
    )
