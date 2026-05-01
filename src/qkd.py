from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class BB84Result:
    sifted_key_bits: int
    final_key_bits: int
    qber: float
    eavesdrop_detected: bool
    key_rate_bps: float
    protocol_latency_ms: float
    backend: str


@dataclass
class DopplerEffects:
    """
    Internal container for translating physical Doppler into BB84 impairments.
    """
    doppler_hz: float
    doppler_khz: float
    sync_error_prob: float
    phase_error_prob: float
    timing_jitter_prob: float
    loss_multiplier: float
    protocol_overhead_ms: float


class BB84Simulator:
    """
    BB84 simulator with Doppler-aware impairments.

    Backward compatibility:
    - experiments.py currently passes only `doppler_penalty`
    - rebuilt topology.py maps physical Doppler (Hz) -> penalty using
      doppler_penalty_scale = 1 / 5000
    - so here we approximately recover Doppler in Hz as:
          doppler_hz ~= doppler_penalty * 5000

    This lets the project remain drop-in compatible
    """

    # doppler_factor = doppler_hz * (1 / 5000)
    DEFAULT_HZ_PER_PENALTY = 5000.0

    def __init__(self, seed: int = 42, use_qiskit: bool = True):
        self.rng = np.random.default_rng(seed)
        self.use_qiskit = use_qiskit

        self.qiskit_available = False
        self.QuantumCircuit = None
        self.transpile = None
        self.AerSimulator = None

        if use_qiskit:
            try:
                from qiskit import QuantumCircuit, transpile
                from qiskit_aer import AerSimulator

                self.QuantumCircuit = QuantumCircuit
                self.transpile = transpile
                self.AerSimulator = AerSimulator
                self.qiskit_available = True
            except Exception:
                self.qiskit_available = False

    def simulate(
        self,
        n_qubits: int,
        channel_loss: float,
        doppler_penalty: float,
        eavesdrop_probability: float = 0.0,
        doppler_hz: Optional[float] = None,
    ) -> BB84Result:
        """
        Main entry point.

        Parameters
        ----------
        n_qubits:
            Number of qubits used in the BB84 exchange.
        channel_loss:
            End-to-end path loss probability from the network layer.
        doppler_penalty:
            Compatibility scalar passed by experiments.py.
        eavesdrop_probability:
            Probability of Eve being present.
        doppler_hz:
            Optional direct physical Doppler shift in Hz for future use.
            If omitted, it is reconstructed from doppler_penalty.
        """
        effects = self._derive_doppler_effects(
            doppler_penalty=doppler_penalty,
            doppler_hz=doppler_hz,
        )

        if self.qiskit_available:
            try:
                return self._simulate_qiskit(
                    n_qubits=n_qubits,
                    channel_loss=channel_loss,
                    eavesdrop_probability=eavesdrop_probability,
                    effects=effects,
                )
            except Exception:
                # Fall back to the analytical implementation if Qiskit simulation fails.
                pass

        return self._simulate_classical(
            n_qubits=n_qubits,
            channel_loss=channel_loss,
            eavesdrop_probability=eavesdrop_probability,
            effects=effects,
        )

    # ------------------------------------------------------------------
    # Doppler modelling
    # ------------------------------------------------------------------

    def _derive_doppler_effects(
        self,
        doppler_penalty: float,
        doppler_hz: Optional[float],
    ) -> DopplerEffects:
        """
        Translate physical Doppler into BB84 impairments.

        The goal is not full optical/radio receiver reconstruction.
        Instead, we map Doppler into:
        - synchronization error probability
        - phase / basis disturbance probability
        - timing jitter probability
        - extra effective loss
        - extra protocol latency
        """
        if doppler_hz is None:
            doppler_hz = max(0.0, doppler_penalty * self.DEFAULT_HZ_PER_PENALTY)

        doppler_khz = doppler_hz / 1000.0

        # Synchronization difficulty grows with Doppler.
        # Tuned so tens to low hundreds of kHz create visible but not catastrophic degradation.
        sync_error_prob = min(0.060, 0.003 + 0.00022 * doppler_khz)

        # Residual phase/frequency mismatch mapped to extra bit flips after measurement.
        phase_error_prob = min(0.045, 0.002 + 0.00014 * doppler_khz)

        # Timing/jitter abstraction for missed symbols / clock drift type effects.
        timing_jitter_prob = min(0.030, 0.001 + 0.00008 * doppler_khz)

        # Extra loss multiplier due to synchronization misses, tracking overhead, etc.
        loss_multiplier = min(1.80, 1.0 + doppler_hz / 300000.0)

        # Protocol latency overhead: acquisition + tracking + reconciliation delay
        protocol_overhead_ms = 0.9 + 0.010 * doppler_khz

        return DopplerEffects(
            doppler_hz=doppler_hz,
            doppler_khz=doppler_khz,
            sync_error_prob=sync_error_prob,
            phase_error_prob=phase_error_prob,
            timing_jitter_prob=timing_jitter_prob,
            loss_multiplier=loss_multiplier,
            protocol_overhead_ms=protocol_overhead_ms,
        )

    # ------------------------------------------------------------------
    # Qiskit backend
    # ------------------------------------------------------------------

    def _simulate_qiskit(
        self,
        n_qubits: int,
        channel_loss: float,
        eavesdrop_probability: float,
        effects: DopplerEffects,
    ) -> BB84Result:
        alice_bits = self.rng.integers(0, 2, size=n_qubits)
        alice_bases = self.rng.integers(0, 2, size=n_qubits)
        bob_bases = self.rng.integers(0, 2, size=n_qubits)

        eve_present = self.rng.random() < eavesdrop_probability
        eve_bases = self.rng.integers(0, 2, size=n_qubits) if eve_present else None

        simulator = self.AerSimulator()
        measured_bits = []

        # Doppler-aware error process:
        # channel_loss handles erasures, while the terms below model
        # synchronization and phase-related decoding degradation.
        noise_rate = min(
            0.30,
            0.006
            + channel_loss * 0.18
            + effects.sync_error_prob * 0.55
            + effects.phase_error_prob
            + effects.timing_jitter_prob * 0.45,
        )

        for i in range(n_qubits):
            qc = self.QuantumCircuit(1, 1)

            # Alice prepares the qubit
            if alice_bits[i] == 1:
                qc.x(0)
            if alice_bases[i] == 1:
                qc.h(0)

            # Eve intercept-resend
            if eve_present:
                if eve_bases[i] == 1:
                    qc.h(0)
                qc.measure(0, 0)

                qc = self.QuantumCircuit(1, 1)

                eve_bit_guess = alice_bits[i]
                if eve_bases[i] != alice_bases[i] and self.rng.random() < 0.5:
                    eve_bit_guess = 1 - eve_bit_guess

                if eve_bit_guess == 1:
                    qc.x(0)
                if eve_bases[i] == 1:
                    qc.h(0)

            # Bob basis selection
            if bob_bases[i] == 1:
                qc.h(0)

            qc.measure(0, 0)

            compiled = self.transpile(qc, simulator)
            result = simulator.run(compiled, shots=1).result()
            counts = result.get_counts()
            bit = int(next(iter(counts.keys())))
            measured_bits.append(bit)

        bob_bits = np.array(measured_bits, dtype=int)

        # Effective transmission mask:
        # network loss + Doppler-induced acquisition/tracking misses
        effective_channel_loss = min(
            0.85,
            channel_loss * effects.loss_multiplier + 0.25 * effects.timing_jitter_prob,
        )

        transmitted = np.ones(n_qubits, dtype=bool)
        transmitted &= self.rng.random(n_qubits) > effective_channel_loss

        # Additional bit flips due to residual frequency/phase misalignment
        noise_mask = self.rng.random(n_qubits) < noise_rate
        bob_bits[noise_mask] = 1 - bob_bits[noise_mask]

        sift_mask = transmitted & (alice_bases == bob_bases)
        sifted_alice = alice_bits[sift_mask]
        sifted_bob = bob_bits[sift_mask]

        sifted_count = int(sift_mask.sum())
        if sifted_count == 0:
            return BB84Result(
                sifted_key_bits=0,
                final_key_bits=0,
                qber=1.0,
                eavesdrop_detected=True,
                key_rate_bps=0.0,
                protocol_latency_ms=0.0,
                backend="qiskit_aer_physical_doppler",
            )

        sample_size = max(1, sifted_count // 5)
        sample_idx = self.rng.choice(sifted_count, size=sample_size, replace=False)
        qber = float(np.mean(sifted_alice[sample_idx] != sifted_bob[sample_idx]))

        # Keep a realistic BB84 threshold
        eavesdrop_detected = qber > 0.11

        usable_after_sampling = max(0, sifted_count - sample_size)

        # Stronger privacy penalty when Doppler is high because tracking
        # uncertainty reduces confidence in the raw key.
        doppler_privacy_penalty = min(0.10, effects.doppler_hz / 1_000_000.0)

        error_correction_penalty = int(
            usable_after_sampling * (qber * 1.20 + effects.sync_error_prob * 0.35)
        )
        privacy_amplification_penalty = int(
            usable_after_sampling * (0.14 + qber + doppler_privacy_penalty)
        )

        final_key_bits = max(
            0,
            usable_after_sampling - error_correction_penalty - privacy_amplification_penalty,
        )

        protocol_latency_ms = (
            6.0
            + (n_qubits * 0.045)
            + channel_loss * 18.0
            + effects.protocol_overhead_ms
            + effects.sync_error_prob * 20.0
            + effects.timing_jitter_prob * 12.0
        )

        key_rate_bps = 0.0 if protocol_latency_ms <= 0 else final_key_bits / (protocol_latency_ms / 1000.0)

        return BB84Result(
            sifted_key_bits=sifted_count,
            final_key_bits=final_key_bits,
            qber=qber,
            eavesdrop_detected=eavesdrop_detected,
            key_rate_bps=key_rate_bps,
            protocol_latency_ms=protocol_latency_ms,
            backend="qiskit_aer_physical_doppler",
        )

    # ------------------------------------------------------------------
    # Analytical fallback backend
    # ------------------------------------------------------------------

    def _simulate_classical(
        self,
        n_qubits: int,
        channel_loss: float,
        eavesdrop_probability: float,
        effects: DopplerEffects,
    ) -> BB84Result:
        alice_bits = self.rng.integers(0, 2, size=n_qubits)
        alice_bases = self.rng.integers(0, 2, size=n_qubits)
        bob_bases = self.rng.integers(0, 2, size=n_qubits)

        eve_present = self.rng.random() < eavesdrop_probability
        eve_bases = self.rng.integers(0, 2, size=n_qubits) if eve_present else None

        effective_channel_loss = min(
            0.85,
            channel_loss * effects.loss_multiplier + 0.25 * effects.timing_jitter_prob,
        )

        transmitted = np.ones(n_qubits, dtype=bool)
        transmitted &= self.rng.random(n_qubits) > effective_channel_loss

        bob_bits = alice_bits.copy()

        if eve_present:
            mismatch = eve_bases != alice_bases
            disturbed = mismatch & (self.rng.random(n_qubits) < 0.5)
            bob_bits[disturbed] = 1 - bob_bits[disturbed]

        # Doppler-aware bit error model
        noise_rate = min(
            0.30,
            0.006
            + channel_loss * 0.18
            + effects.sync_error_prob * 0.55
            + effects.phase_error_prob
            + effects.timing_jitter_prob * 0.45,
        )

        noise_mask = self.rng.random(n_qubits) < noise_rate
        bob_bits[noise_mask] = 1 - bob_bits[noise_mask]

        sift_mask = transmitted & (alice_bases == bob_bases)
        sifted_alice = alice_bits[sift_mask]
        sifted_bob = bob_bits[sift_mask]

        sifted_count = int(sift_mask.sum())
        if sifted_count == 0:
            return BB84Result(
                sifted_key_bits=0,
                final_key_bits=0,
                qber=1.0,
                eavesdrop_detected=True,
                key_rate_bps=0.0,
                protocol_latency_ms=0.0,
                backend="analytical_physical_doppler",
            )

        sample_size = max(1, sifted_count // 5)
        sample_idx = self.rng.choice(sifted_count, size=sample_size, replace=False)
        qber = float(np.mean(sifted_alice[sample_idx] != sifted_bob[sample_idx]))

        eavesdrop_detected = qber > 0.11

        usable_after_sampling = max(0, sifted_count - sample_size)
        doppler_privacy_penalty = min(0.10, effects.doppler_hz / 1_000_000.0)

        error_correction_penalty = int(
            usable_after_sampling * (qber * 1.20 + effects.sync_error_prob * 0.35)
        )
        privacy_amplification_penalty = int(
            usable_after_sampling * (0.14 + qber + doppler_privacy_penalty)
        )

        final_key_bits = max(
            0,
            usable_after_sampling - error_correction_penalty - privacy_amplification_penalty,
        )

        protocol_latency_ms = (
            3.0
            + (n_qubits * 0.020)
            + channel_loss * 18.0
            + effects.protocol_overhead_ms
            + effects.sync_error_prob * 20.0
            + effects.timing_jitter_prob * 12.0
        )

        key_rate_bps = 0.0 if protocol_latency_ms <= 0 else final_key_bits / (protocol_latency_ms / 1000.0)

        return BB84Result(
            sifted_key_bits=sifted_count,
            final_key_bits=final_key_bits,
            qber=qber,
            eavesdrop_detected=eavesdrop_detected,
            key_rate_bps=key_rate_bps,
            protocol_latency_ms=protocol_latency_ms,
            backend="analytical_physical_doppler",
        )