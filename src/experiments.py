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
    Select the Doppler value to inject into BB84.

    We use peak path Doppler as the main impairment driver because synchronization
    and tracking performance are usually dominated by the worst instantaneous or
    worst-link Doppler condition rather than the sum of all link Dopplers.

    Fallback order:
      1. path_doppler_hz_peak
      2. path_doppler_hz_total
      3. reconstruct from path_doppler_penalty
    """
    if "path_doppler_hz_peak" in pm and pm["path_doppler_hz_peak"] is not None:
        return float(pm["path_doppler_hz_peak"])

    if "path_doppler_hz_total" in pm and pm["path_doppler_hz_total"] is not None:
        return float(pm["path_doppler_hz_total"])

    # Backward compatibility fallback
    if "path_doppler_penalty" in pm and pm["path_doppler_penalty"] is not None:
        return float(pm["path_doppler_penalty"]) * 5000.0

    return 0.0


def run_experiment(scenario: ScenarioConfig, runs: int = 20, seed: int = 42) -> pd.DataFrame:
    rows: List[dict] = []
    pqc_sim = PQCSimulator()
    qkd_sim = BB84Simulator(seed=seed, use_qiskit=True)

    for i in range(runs):
        topo = LEONetwork(seed=seed + i)
        topo.assign_link_profiles(scenario)

        src, dst = topo.random_ground_pair()
        path = topo.shortest_path(src, dst)
        pm = topo.path_metrics(path)

        effective_doppler_hz = _select_effective_doppler_hz(pm)

        eavesdrop_prob = 0.12 if scenario.name == "baseline" else (0.18 if scenario.name == "stressed" else 0.25)

        qkd = qkd_sim.simulate(
            n_qubits=scenario.qkd_qubits,
            channel_loss=pm["path_loss_prob"],
            doppler_penalty=pm["path_doppler_penalty"],   # kept for compatibility
            doppler_hz=effective_doppler_hz,              # new direct physical input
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
                        "source": src,
                        "destination": dst,
                        "path": " -> ".join(path),

                        # Existing path metrics
                        **pm,

                        # New explicit experiment-level Doppler field actually used by BB84
                        "effective_doppler_hz": effective_doppler_hz,

                        # Scheme-level outputs
                        "scheme": r.scheme,
                        "session_latency_ms": r.session_latency_ms,
                        "secure_throughput_mbps": r.secure_throughput_mbps,
                        "key_rate_bps": r.key_rate_bps,
                        "security_score": r.security_score,
                        "migration_score": r.migration_score,
                        "detected_attack": r.detected_attack,

                        # Use-case evaluation
                        "use_case": use_case["name"],
                        "composite_score": composite_score,

                        # QKD details
                        "qber": qber_value,
                        "sifted_key_bits": sifted_key_bits,
                        "final_key_bits": final_key_bits,
                        "qkd_protocol_latency_ms": qkd_protocol_latency_ms,
                        "qkd_backend": qkd_backend,

                        # PQC details
                        "pqc_total_latency_ms": pqc.total_latency_ms,
                        "pqc_mode": pqc.mode,
                    }
                )

    return pd.DataFrame(rows)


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

            # New physical Doppler summaries
            effective_doppler_hz=("effective_doppler_hz", "mean"),
            path_doppler_hz_peak=("path_doppler_hz_peak", "mean"),
            path_doppler_hz_total=("path_doppler_hz_total", "mean"),
            path_avg_radial_velocity_mps=("path_avg_radial_velocity_mps", "mean"),
            path_avg_elevation_deg=("path_avg_elevation_deg", "mean"),
        )
    )

    summary.to_csv(summary_path, index=False)
    return csv_path, summary_path