from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd

from config import ScenarioConfig, USE_CASES
from hybrid import CryptoAgilityLayer
from pqc import PQCSimulator
from qkd import BB84Simulator
from topology import LEONetwork


def _select_effective_doppler_hz(pm: dict) -> float:
    """
    Select the Doppler value injected into BB84.
    Peak path Doppler is used because tracking and synchronization are usually
    dominated by the worst link in the path.
    """
    if pm.get("path_doppler_hz_peak") is not None:
        return float(pm["path_doppler_hz_peak"])
    if pm.get("path_doppler_hz_total") is not None:
        return float(pm["path_doppler_hz_total"])
    if pm.get("path_doppler_penalty") is not None:
        return float(pm["path_doppler_penalty"]) * 5000.0
    return 0.0


def _time_for_run(scenario: ScenarioConfig, run_index: int, total_runs: int) -> float:
    """
    Spread runs across the orbital pass instead of always using t=0.
    This makes each run sample a different satellite longitude/latitude state.
    """
    if total_runs <= 1:
        return 0.0
    frac = run_index / max(1, total_runs - 1)
    return frac * scenario.simulation_duration_s


def run_experiment(scenario: ScenarioConfig, runs: int = 20, seed: int = 42) -> pd.DataFrame:
    rows: List[dict] = []
    pqc_sim = PQCSimulator()
    qkd_sim = BB84Simulator(seed=seed, use_qiskit=True)

    for i in range(runs):
        time_s = _time_for_run(scenario, i, runs)

        topo = LEONetwork(seed=seed + i)
        topo.assign_link_profiles(scenario, time_s=time_s)

        src, dst = topo.random_ground_pair()
        path = topo.shortest_path(src, dst)
        pm = topo.path_metrics(path)

        effective_doppler_hz = _select_effective_doppler_hz(pm)

        eavesdrop_prob = 0.12 if scenario.name == "baseline" else (0.18 if scenario.name == "stressed" else 0.25)

        qkd = qkd_sim.simulate(
            n_qubits=scenario.qkd_qubits,
            channel_loss=pm["path_loss_prob"],
            doppler_penalty=pm["path_doppler_penalty"],
            doppler_hz=effective_doppler_hz,
            eavesdrop_probability=eavesdrop_prob,
        )

        pqc = pqc_sim.measured_or_modelled(
            kem_ms=scenario.pqc_kem_ms,
            sig_ms=scenario.pqc_sig_ms,
            load_factor=scenario.load_factor,
        )

        results = CryptoAgilityLayer.fuse_metrics(
            path_capacity_mbps=pm["path_capacity_mbps"],
            base_path_latency_ms=pm["path_latency_ms"] + pm["path_jitter_ms"] + scenario.classical_setup_ms,
            pqc=pqc,
            qkd=qkd,
        )

        # Collect node geo for source/destination and path satellites
        source_state = topo.node_states[src]
        destination_state = topo.node_states[dst]
        path_satellites = [n for n in path if n.startswith("SAT-")]
        first_sat = path_satellites[0] if path_satellites else None
        first_sat_state = topo.node_states[first_sat] if first_sat else None

        for use_case in USE_CASES:
            for r in results:
                composite_score = (
                    use_case["security_weight"] * r.security_score
                    + use_case["latency_weight"] * (1.0 / max(1.0, r.session_latency_ms / 20.0))
                    + use_case["throughput_weight"] * min(1.0, r.secure_throughput_mbps / 100.0)
                    + use_case["availability_weight"] * (1.0 - pm["path_loss_prob"])
                )

                if r.scheme == "PQC-only":
                    qber_value = 0.0
                    sifted_key_bits = 0
                    final_key_bits = 0
                    qkd_protocol_latency_ms = 0.0
                    qkd_backend = "not_applicable"
                else:
                    qber_value = qkd.qber
                    sifted_key_bits = qkd.sifted_key_bits
                    final_key_bits = qkd.final_key_bits
                    qkd_protocol_latency_ms = qkd.protocol_latency_ms
                    qkd_backend = qkd.backend

                rows.append(
                    {
                        "scenario": scenario.name,
                        "run": i,
                        "time_s": time_s,
                        "source": src,
                        "source_latitude_deg": source_state.latitude_deg,
                        "source_longitude_deg": source_state.longitude_deg,
                        "destination": dst,
                        "destination_latitude_deg": destination_state.latitude_deg,
                        "destination_longitude_deg": destination_state.longitude_deg,
                        "first_satellite": first_sat or "none",
                        "first_satellite_latitude_deg": first_sat_state.latitude_deg if first_sat_state else None,
                        "first_satellite_longitude_deg": first_sat_state.longitude_deg if first_sat_state else None,
                        "path": " -> ".join(path),
                        **pm,
                        "effective_doppler_hz": effective_doppler_hz,
                        "scheme": r.scheme,
                        "session_latency_ms": r.session_latency_ms,
                        "secure_throughput_mbps": r.secure_throughput_mbps,
                        "key_rate_bps": r.key_rate_bps,
                        "security_score": r.security_score,
                        "migration_score": r.migration_score,
                        "detected_attack": r.detected_attack,
                        "use_case": use_case["name"],
                        "composite_score": composite_score,
                        "qber": qber_value,
                        "sifted_key_bits": sifted_key_bits,
                        "final_key_bits": final_key_bits,
                        "qkd_protocol_latency_ms": qkd_protocol_latency_ms,
                        "qkd_backend": qkd_backend,
                        "pqc_total_latency_ms": pqc.total_latency_ms,
                        "pqc_mode": pqc.mode,
                    }
                )

    return pd.DataFrame(rows)


def generate_mobility_trace(scenario: ScenarioConfig, seed: int = 42) -> pd.DataFrame:
    topo = LEONetwork(seed=seed)
    return topo.mobility_trace(scenario)


def save_results(df: pd.DataFrame, output_dir: str | Path = "results") -> tuple[Path, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    csv_path = out / "experiment_results.csv"
    summary_path = out / "summary_by_scheme.csv"

    df.to_csv(csv_path, index=False)

    summary = (
        df.groupby(["scenario", "scheme", "use_case"], as_index=False)
        .agg(
            session_latency_ms=("session_latency_ms", "mean"),
            secure_throughput_mbps=("secure_throughput_mbps", "mean"),
            key_rate_bps=("key_rate_bps", "mean"),
            security_score=("security_score", "mean"),
            migration_score=("migration_score", "mean"),
            composite_score=("composite_score", "mean"),
            detected_attack_rate=("detected_attack", "mean"),
            qber=("qber", "mean"),
            effective_doppler_hz=("effective_doppler_hz", "mean"),
            path_doppler_hz_peak=("path_doppler_hz_peak", "mean"),
            path_doppler_hz_total=("path_doppler_hz_total", "mean"),
            path_signed_doppler_hz_total=("path_signed_doppler_hz_total", "mean"),
            path_avg_radial_velocity_mps=("path_avg_radial_velocity_mps", "mean"),
            path_avg_elevation_deg=("path_avg_elevation_deg", "mean"),
            path_visibility_ratio=("path_visibility_ratio", "mean"),
        )
    )

    summary.to_csv(summary_path, index=False)
    return csv_path, summary_path
