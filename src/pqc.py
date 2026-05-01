from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Optional


@dataclass
class PQCResult:
    kem_latency_ms: float
    signature_latency_ms: float
    total_latency_ms: float
    throughput_penalty_mbps: float
    success: bool
    mode: str


class PQCSimulator:
    def __init__(self):
        self.liboqs_available = False
        self.oqs = None
        try:
            import oqs  # type: ignore
            self.liboqs_available = True
            self.oqs = oqs
        except Exception:
            self.liboqs_available = False
            self.oqs = None

    def measured_or_modelled(
        self,
        kem_ms: float,
        sig_ms: float,
        load_factor: float,
        mode: str = "ML-KEM+ML-DSA",
    ) -> PQCResult:
        if self.liboqs_available:
            try:
                t0 = time.perf_counter()
                with self.oqs.KeyEncapsulation("ML-KEM-768") as client:
                    public_key = client.generate_keypair()
                    ciphertext, secret_server = client.encap_secret(public_key)
                    _ = client.decap_secret(ciphertext)
                kem_latency_ms = (time.perf_counter() - t0) * 1000

                t1 = time.perf_counter()
                with self.oqs.Signature("ML-DSA-65") as signer:
                    public_key = signer.generate_keypair()
                    msg = b"secure satellite communication architecture"
                    sig = signer.sign(msg)
                    _ = signer.verify(msg, sig, public_key)
                sig_latency_ms = (time.perf_counter() - t1) * 1000

                total = kem_latency_ms + sig_latency_ms
                return PQCResult(
                    kem_latency_ms=kem_latency_ms,
                    signature_latency_ms=sig_latency_ms,
                    total_latency_ms=total,
                    throughput_penalty_mbps=5.0 * load_factor,
                    success=True,
                    mode=mode + " (measured)",
                )
            except Exception:
                pass

        kem_latency_ms = kem_ms * load_factor
        sig_latency_ms = sig_ms * (0.9 + 0.2 * load_factor)
        total = kem_latency_ms + sig_latency_ms
        throughput_penalty_mbps = 4.5 * load_factor + 0.15 * total
        return PQCResult(
            kem_latency_ms=kem_latency_ms,
            signature_latency_ms=sig_latency_ms,
            total_latency_ms=total,
            throughput_penalty_mbps=throughput_penalty_mbps,
            success=True,
            mode=mode + " (modelled)",
        )
