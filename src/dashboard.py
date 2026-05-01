from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from config import SCENARIOS
from experiments import run_experiment


st.set_page_config(page_title="Secure SatCom Simulator", layout="wide")

st.title("Secure Satellite Communication Architecture")
st.caption(
    "Comparative integration of PQC and BB84/QKD in simplified LEO satellite architectures with physics-based Doppler modelling"
)

scenario_options = ["all"] + list(SCENARIOS.keys())

col1, col2, col3 = st.columns(3)
scenario_name = col1.selectbox("Scenario", scenario_options, index=0)
runs = col2.slider("Runs", min_value=5, max_value=100, value=20, step=5)
seed = col3.number_input("Seed", min_value=1, max_value=9999, value=42)

if st.button("Run Simulation"):
    frames = []

    selected_scenarios = list(SCENARIOS.keys()) if scenario_name == "all" else [scenario_name]

    for idx, sc_name in enumerate(selected_scenarios):
        df_sc = run_experiment(SCENARIOS[sc_name], runs=runs, seed=seed + idx * 1000)
        frames.append(df_sc)

    df = pd.concat(frames, ignore_index=True)

    st.subheader("Raw Results")
    st.dataframe(df, use_container_width=True)

    # ------------------------------------------------------------------
    # Summary tables
    # ------------------------------------------------------------------

    st.subheader("Average by Scenario and Scheme")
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
            total_doppler_hz=("path_doppler_hz_total", "mean"),
            avg_radial_velocity_mps=("path_avg_radial_velocity_mps", "mean"),
            avg_elevation_deg=("path_avg_elevation_deg", "mean"),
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

    st.dataframe(summary, use_container_width=True)

    scheme_summary = (
        df.groupby(["scheme"], as_index=False)
        .agg(
            latency_ms=("session_latency_ms", "mean"),
            throughput_mbps=("secure_throughput_mbps", "mean"),
            key_rate_bps=("key_rate_bps", "mean"),
            security_score=("security_score", "mean"),
            qber=("qber", "mean"),
            attack_detection_rate=("detected_attack", "mean"),
            effective_doppler_hz=("effective_doppler_hz", "mean"),
            peak_doppler_hz=("path_doppler_hz_peak", "mean"),
            total_doppler_hz=("path_doppler_hz_total", "mean"),
            avg_radial_velocity_mps=("path_avg_radial_velocity_mps", "mean"),
            avg_elevation_deg=("path_avg_elevation_deg", "mean"),
            composite_score=("composite_score", "mean"),
        )
    )

    scheme_summary["scheme_label"] = scheme_summary["scheme"].replace(
        {
            "Hybrid PQC+QKD": "Hybrid",
            "QKD-only (BB84)": "QKD",
            "PQC-only": "PQC",
        }
    )

    # ------------------------------------------------------------------
    # Core performance comparisons across scenarios
    # ------------------------------------------------------------------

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
    fig_latency.update_layout(
        template="plotly_dark",
        xaxis_title="Scenario",
        yaxis_title="Latency (ms)",
        margin=dict(t=60, b=40, l=40, r=40),
    )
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
    fig_throughput.update_layout(
        template="plotly_dark",
        xaxis_title="Scenario",
        yaxis_title="Throughput (Mbps)",
        margin=dict(t=60, b=40, l=40, r=40),
    )
    st.plotly_chart(fig_throughput, use_container_width=True)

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
    fig_security.update_layout(
        template="plotly_dark",
        xaxis_title="Scenario",
        yaxis_title="Security Score",
        margin=dict(t=60, b=40, l=40, r=40),
    )
    st.plotly_chart(fig_security, use_container_width=True)

    perf_col1, perf_col2 = st.columns(2)

    with perf_col1:
        fig_qber = px.bar(
            summary,
            x="scenario",
            y="qber",
            color="scheme_label",
            barmode="group",
            text="qber",
            title="QBER Across Scenarios",
        )
        fig_qber.update_traces(texttemplate="%{text:.4f}", textposition="outside", cliponaxis=False)
        fig_qber.update_layout(
            template="plotly_dark",
            xaxis_title="Scenario",
            yaxis_title="QBER",
            margin=dict(t=60, b=40, l=40, r=40),
        )
        st.plotly_chart(fig_qber, use_container_width=True)

    with perf_col2:
        fig_attack = px.bar(
            summary,
            x="scenario",
            y="attack_detection_rate",
            color="scheme_label",
            barmode="group",
            text="attack_detection_rate",
            title="Attack Detection Rate Across Scenarios",
        )
        fig_attack.update_traces(texttemplate="%{text:.2f}", textposition="outside", cliponaxis=False)
        fig_attack.update_layout(
            template="plotly_dark",
            xaxis_title="Scenario",
            yaxis_title="Detection Rate",
            margin=dict(t=60, b=40, l=40, r=40),
        )
        st.plotly_chart(fig_attack, use_container_width=True)

    fig_composite = px.bar(
        summary,
        x="scenario",
        y="composite_score",
        color="scheme_label",
        barmode="group",
        text="composite_score",
        title="Composite Score Across Scenarios",
    )
    fig_composite.update_traces(texttemplate="%{text:.2f}", textposition="outside", cliponaxis=False)
    fig_composite.update_layout(
        template="plotly_dark",
        xaxis_title="Scenario",
        yaxis_title="Composite Score",
        margin=dict(t=60, b=40, l=40, r=40),
    )
    st.plotly_chart(fig_composite, use_container_width=True)

    # ------------------------------------------------------------------
    # Physical Doppler comparison across scenarios
    # ------------------------------------------------------------------

    st.subheader("Scenario-Wide Doppler Comparison")

    doppler_col1, doppler_col2 = st.columns(2)

    with doppler_col1:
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
        fig_eff_doppler.update_layout(
            template="plotly_dark",
            xaxis_title="Scenario",
            yaxis_title="Effective Doppler (Hz)",
            margin=dict(t=60, b=40, l=40, r=40),
        )
        st.plotly_chart(fig_eff_doppler, use_container_width=True)

    with doppler_col2:
        fig_peak_doppler = px.bar(
            summary,
            x="scenario",
            y="peak_doppler_hz",
            color="scheme_label",
            barmode="group",
            text="peak_doppler_hz",
            title="Peak Path Doppler Across Scenarios",
        )
        fig_peak_doppler.update_traces(texttemplate="%{text:.0f}", textposition="outside", cliponaxis=False)
        fig_peak_doppler.update_layout(
            template="plotly_dark",
            xaxis_title="Scenario",
            yaxis_title="Peak Doppler (Hz)",
            margin=dict(t=60, b=40, l=40, r=40),
        )
        st.plotly_chart(fig_peak_doppler, use_container_width=True)

    doppler_col3, doppler_col4 = st.columns(2)

    with doppler_col3:
        fig_total_doppler = px.bar(
            summary,
            x="scenario",
            y="total_doppler_hz",
            color="scheme_label",
            barmode="group",
            text="total_doppler_hz",
            title="Total Path Doppler Across Scenarios",
        )
        fig_total_doppler.update_traces(texttemplate="%{text:.0f}", textposition="outside", cliponaxis=False)
        fig_total_doppler.update_layout(
            template="plotly_dark",
            xaxis_title="Scenario",
            yaxis_title="Total Doppler (Hz)",
            margin=dict(t=60, b=40, l=40, r=40),
        )
        st.plotly_chart(fig_total_doppler, use_container_width=True)

    with doppler_col4:
        fig_radial_velocity = px.bar(
            summary,
            x="scenario",
            y="avg_radial_velocity_mps",
            color="scheme_label",
            barmode="group",
            text="avg_radial_velocity_mps",
            title="Average Radial Velocity Across Scenarios",
        )
        fig_radial_velocity.update_traces(texttemplate="%{text:.1f}", textposition="outside", cliponaxis=False)
        fig_radial_velocity.update_layout(
            template="plotly_dark",
            xaxis_title="Scenario",
            yaxis_title="Radial Velocity (m/s)",
            margin=dict(t=60, b=40, l=40, r=40),
        )
        st.plotly_chart(fig_radial_velocity, use_container_width=True)

    fig_elevation = px.bar(
        summary,
        x="scenario",
        y="avg_elevation_deg",
        color="scheme_label",
        barmode="group",
        text="avg_elevation_deg",
        title="Average Elevation Angle Across Scenarios",
    )
    fig_elevation.update_traces(texttemplate="%{text:.2f}", textposition="outside", cliponaxis=False)
    fig_elevation.update_layout(
        template="plotly_dark",
        xaxis_title="Scenario",
        yaxis_title="Elevation (deg)",
        margin=dict(t=60, b=40, l=40, r=40),
    )
    st.plotly_chart(fig_elevation, use_container_width=True)

    # ------------------------------------------------------------------
    # Relationship plots
    # ------------------------------------------------------------------

    st.subheader("Doppler Relationships Across All Scenarios")

    qkd_df = df[df["scheme"] != "PQC-only"].copy()

    rel_col1, rel_col2 = st.columns(2)

    with rel_col1:
        fig_qber_doppler = px.scatter(
            qkd_df,
            x="effective_doppler_hz",
            y="qber",
            color="scenario",
            symbol="scheme",
            hover_data=["run", "path", "path_doppler_hz_peak", "path_doppler_hz_total"],
            title="QBER vs Effective Doppler",
        )
        fig_qber_doppler.update_layout(
            template="plotly_dark",
            xaxis_title="Effective Doppler (Hz)",
            yaxis_title="QBER",
            margin=dict(t=60, b=40, l=40, r=40),
        )
        st.plotly_chart(fig_qber_doppler, use_container_width=True)

    with rel_col2:
        fig_keyrate_doppler = px.scatter(
            qkd_df,
            x="effective_doppler_hz",
            y="key_rate_bps",
            color="scenario",
            symbol="scheme",
            hover_data=["run", "path", "path_doppler_hz_peak", "path_doppler_hz_total"],
            title="Key Rate vs Effective Doppler",
        )
        fig_keyrate_doppler.update_layout(
            template="plotly_dark",
            xaxis_title="Effective Doppler (Hz)",
            yaxis_title="Key Rate (bps)",
            margin=dict(t=60, b=40, l=40, r=40),
        )
        st.plotly_chart(fig_keyrate_doppler, use_container_width=True)

    rel_col3, rel_col4 = st.columns(2)

    with rel_col3:
        fig_latency_doppler = px.scatter(
            df,
            x="effective_doppler_hz",
            y="session_latency_ms",
            color="scenario",
            symbol="scheme",
            hover_data=["run", "path", "path_doppler_hz_peak", "path_doppler_hz_total"],
            title="Session Latency vs Effective Doppler",
        )
        fig_latency_doppler.update_layout(
            template="plotly_dark",
            xaxis_title="Effective Doppler (Hz)",
            yaxis_title="Session Latency (ms)",
            margin=dict(t=60, b=40, l=40, r=40),
        )
        st.plotly_chart(fig_latency_doppler, use_container_width=True)

    with rel_col4:
        fig_throughput_doppler = px.scatter(
            df,
            x="effective_doppler_hz",
            y="secure_throughput_mbps",
            color="scenario",
            symbol="scheme",
            hover_data=["run", "path", "path_doppler_hz_peak", "path_doppler_hz_total"],
            title="Throughput vs Effective Doppler",
        )
        fig_throughput_doppler.update_layout(
            template="plotly_dark",
            xaxis_title="Effective Doppler (Hz)",
            yaxis_title="Secure Throughput (Mbps)",
            margin=dict(t=60, b=40, l=40, r=40),
        )
        st.plotly_chart(fig_throughput_doppler, use_container_width=True)

    # ------------------------------------------------------------------
    # Scheme-only overall comparison
    # ------------------------------------------------------------------

    st.subheader("Overall Average by Scheme")

    overall_col1, overall_col2, overall_col3 = st.columns(3)

    with overall_col1:
        fig_scheme_latency = px.bar(
            scheme_summary,
            x="scheme_label",
            y="latency_ms",
            text="latency_ms",
            color="scheme_label",
            title="Overall Latency by Scheme",
        )
        fig_scheme_latency.update_traces(texttemplate="%{text:.2f}", textposition="outside", cliponaxis=False)
        fig_scheme_latency.update_layout(
            template="plotly_dark",
            xaxis_title="Scheme",
            yaxis_title="Latency (ms)",
            showlegend=False,
            margin=dict(t=60, b=40, l=40, r=40),
        )
        st.plotly_chart(fig_scheme_latency, use_container_width=True)

    with overall_col2:
        fig_scheme_throughput = px.bar(
            scheme_summary,
            x="scheme_label",
            y="throughput_mbps",
            text="throughput_mbps",
            color="scheme_label",
            title="Overall Throughput by Scheme",
        )
        fig_scheme_throughput.update_traces(texttemplate="%{text:.2f}", textposition="outside", cliponaxis=False)
        fig_scheme_throughput.update_layout(
            template="plotly_dark",
            xaxis_title="Scheme",
            yaxis_title="Throughput (Mbps)",
            showlegend=False,
            margin=dict(t=60, b=40, l=40, r=40),
        )
        st.plotly_chart(fig_scheme_throughput, use_container_width=True)

    with overall_col3:
        fig_scheme_security = px.bar(
            scheme_summary,
            x="scheme_label",
            y="security_score",
            text="security_score",
            color="scheme_label",
            title="Overall Security by Scheme",
        )
        fig_scheme_security.update_traces(texttemplate="%{text:.2f}", textposition="outside", cliponaxis=False)
        fig_scheme_security.update_layout(
            template="plotly_dark",
            xaxis_title="Scheme",
            yaxis_title="Security Score",
            showlegend=False,
            margin=dict(t=60, b=40, l=40, r=40),
        )
        st.plotly_chart(fig_scheme_security, use_container_width=True)

    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download CSV",
        csv,
        file_name="secure_satcom_results.csv",
        mime="text/csv",
    )