from __future__ import annotations

from dataclasses import dataclass

from pqc import PQCResult
from qkd import BB84Result


@dataclass
class HybridResult:
    scheme: str
    session_latency_ms: float
    secure_throughput_mbps: float
    key_rate_bps: float
    security_score: float
    migration_score: float
    detected_attack: bool


class CryptoAgilityLayer:
    @staticmethod
    def fuse_metrics(
        path_capacity_mbps: float,
        base_path_latency_ms: float,
        pqc: PQCResult,
        qkd: BB84Result,
    ) -> list[HybridResult]:
        pqc_only_latency = base_path_latency_ms + pqc.total_latency_ms
        qkd_only_latency = base_path_latency_ms + qkd.protocol_latency_ms
        hybrid_latency = base_path_latency_ms + pqc.total_latency_ms + 0.55 * qkd.protocol_latency_ms

        pqc_throughput = max(0.1, path_capacity_mbps - pqc.throughput_penalty_mbps)
        qkd_throughput = max(0.1, path_capacity_mbps * 0.72)
        hybrid_throughput = max(0.1, min(pqc_throughput * 0.88, qkd_throughput * 1.08))

        pqc_security = 0.84
        qkd_security = 0.96 if not qkd.eavesdrop_detected else 0.91
        hybrid_security = min(0.99, 0.5 * pqc_security + 0.6 * qkd_security)

        return [
            HybridResult(
                scheme="PQC-only",
                session_latency_ms=pqc_only_latency,
                secure_throughput_mbps=pqc_throughput,
                key_rate_bps=0.0,
                security_score=pqc_security,
                migration_score=0.96,
                detected_attack=False,
            ),
            HybridResult(
                scheme="QKD-only (BB84)",
                session_latency_ms=qkd_only_latency,
                secure_throughput_mbps=qkd_throughput,
                key_rate_bps=qkd.key_rate_bps,
                security_score=qkd_security,
                migration_score=0.58,
                detected_attack=qkd.eavesdrop_detected,
            ),
            HybridResult(
                scheme="Hybrid PQC+QKD",
                session_latency_ms=hybrid_latency,
                secure_throughput_mbps=hybrid_throughput,
                key_rate_bps=qkd.key_rate_bps,
                security_score=hybrid_security,
                migration_score=0.87,
                detected_attack=qkd.eavesdrop_detected,
            ),
        ]