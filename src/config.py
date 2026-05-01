from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class ScenarioConfig:
    """
    Central configuration for the secure satellite communication architecture simulator.
    This keeps the existing fields used by the rest of the project, while also adding
    physics-based Doppler parameters and simple constellation controls.
    """

    # Scenario identity
    name: str

    # Existing system / performance knobs (kept for compatibility)
    latency_scale: float = 1.0
    jitter_scale: float = 1.0
    loss_scale: float = 1.0
    load_factor: float = 1.0
    qkd_qubits: int = 256
    pqc_kem_ms: float = 7.5
    pqc_sig_ms: float = 4.0
    classical_setup_ms: float = 2.5
    traffic_mbps: float = 50.0

    # ------------------------------------------------------------------
    # Physics-based LEO / Doppler parameters
    # ------------------------------------------------------------------

    # Toggle for physical Doppler modelling
    use_physical_doppler: bool = True

    # Carrier frequency used for Doppler calculation
    # Example S-band ~ 2.2 GHz
    carrier_frequency_hz: float = 2.2e9

    # Orbit / Earth parameters
    earth_radius_km: float = 6371.0
    leo_altitude_km: float = 550.0
    earth_rotation_rad_s: float = 7.2921159e-5
    gravitational_mu_m3_s2: float = 3.986004418e14

    # Constellation layout
    orbital_planes: int = 3
    satellites_per_plane: int = 4

    # Ground stations for UK-centric use case analysis
    # (name, latitude_deg, longitude_deg)
    ground_station_coords: Tuple[Tuple[str, float, float], ...] = (
        ("GS-London", 51.5074, -0.1278),
        ("GS-Edinburgh", 55.9533, -3.1883),
        ("GS-Belfast", 54.5973, -5.9301),
    )

    # Link shaping / abstraction knobs
    ground_link_capacity_mbps_range: Tuple[float, float] = (120.0, 260.0)
    intersat_link_capacity_mbps_range: Tuple[float, float] = (220.0, 520.0)

    # Jitter and non-Doppler loss are still abstracted because the project is
    # comparative, not full RF/PHY reconstruction.
    sat_link_jitter_ms_range: Tuple[float, float] = (0.15, 0.80)
    ground_link_jitter_ms_range: Tuple[float, float] = (0.30, 1.50)

    base_link_loss_range: Tuple[float, float] = (0.002, 0.012)
    ground_extra_loss_range: Tuple[float, float] = (0.001, 0.008)

    # Doppler-to-impairment mapping used by downstream BB84 abstraction.
    # This keeps compatibility with your existing qkd.py which expects
    # "path_doppler_penalty" as a moderate scalar rather than raw Hz.
    doppler_penalty_scale: float = 1.0 / 5000.0  # Hz -> penalty scaling
    doppler_latency_scale_ms_per_khz: float = 0.015

    # Optional scenario-level disturbance terms
    # These let stressed/extreme cases remain visibly different even with
    # physical Doppler enabled.
    additional_doppler_noise_hz: float = 0.0
    atmospheric_loss_bias: float = 0.0


SCENARIOS: Dict[str, ScenarioConfig] = {
    "baseline": ScenarioConfig(
        name="baseline",
        latency_scale=1.00,
        jitter_scale=1.00,
        loss_scale=1.00,
        load_factor=1.00,
        qkd_qubits=256,
        pqc_kem_ms=7.5,
        pqc_sig_ms=4.0,
        classical_setup_ms=2.5,
        traffic_mbps=50.0,
        carrier_frequency_hz=2.2e9,
        additional_doppler_noise_hz=0.0,
        atmospheric_loss_bias=0.0,
    ),
    "stressed": ScenarioConfig(
        name="stressed",
        latency_scale=1.08,
        jitter_scale=1.40,
        loss_scale=1.35,
        load_factor=1.35,
        qkd_qubits=384,
        pqc_kem_ms=9.0,
        pqc_sig_ms=5.2,
        classical_setup_ms=3.0,
        traffic_mbps=70.0,
        carrier_frequency_hz=2.2e9,
        additional_doppler_noise_hz=2500.0,
        atmospheric_loss_bias=0.004,
    ),
    "extreme": ScenarioConfig(
        name="extreme",
        latency_scale=1.15,
        jitter_scale=1.90,
        loss_scale=1.90,
        load_factor=1.75,
        qkd_qubits=512,
        pqc_kem_ms=11.0,
        pqc_sig_ms=6.0,
        classical_setup_ms=3.5,
        traffic_mbps=90.0,
        carrier_frequency_hz=2.2e9,
        additional_doppler_noise_hz=6000.0,
        atmospheric_loss_bias=0.010,
    ),
}


USE_CASES: List[dict] = [
    {
        "name": "Emergency backhaul",
        "security_weight": 0.85,
        "latency_weight": 0.75,
        "throughput_weight": 0.55,
        "availability_weight": 0.90,
    },
    {
        "name": "ISR / defence relay",
        "security_weight": 0.95,
        "latency_weight": 0.70,
        "throughput_weight": 0.45,
        "availability_weight": 0.95,
    },
    {
        "name": "Remote sensing distribution",
        "security_weight": 0.70,
        "latency_weight": 0.50,
        "throughput_weight": 0.85,
        "availability_weight": 0.75,
    },
]