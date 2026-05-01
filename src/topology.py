from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Tuple

import networkx as nx

from config import ScenarioConfig


# Speed of light
C_MPS = 299_792_458.0


@dataclass
class NodeState:
    """
    Physical state of a node in simplified Earth-centered coordinates.
    Units:
      - position in meters
      - velocity in meters/second
      - latitude / longitude in degrees
    """
    name: str
    kind: str  # "sat" or "ground"
    position_m: Tuple[float, float, float]
    velocity_mps: Tuple[float, float, float]
    latitude_deg: float
    longitude_deg: float
    plane_id: int = -1
    sat_index_in_plane: int = -1


@dataclass
class LinkProfile:
    """
    Stores per-link physical / performance properties.
    """
    distance_km: float
    base_latency_ms: float
    jitter_ms: float
    loss_prob: float
    doppler_factor: float         # Compatibility scalar for old BB84 pipeline
    doppler_hz: float             # Physical Doppler shift magnitude
    radial_velocity_mps: float    # Relative LOS radial speed
    capacity_mbps: float
    elevation_deg: float | None = None


class LEONetwork:
    """
    Simplified LEO satellite communication architecture with:
    - constellation graph topology
    - UK ground stations
    - physics-based Doppler estimation
    - compatibility with the rest of the current project
    """

    def __init__(self, satellites: int = 12, ground_stations: int = 3, seed: int = 42):
        self.rng = random.Random(seed)
        self.graph = nx.Graph()
        self.satellites = satellites
        self.ground_stations = ground_stations

        self.node_states: Dict[str, NodeState] = {}
        self._build()

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def _build(self) -> None:
        for i in range(self.satellites):
            self.graph.add_node(f"SAT-{i}", kind="sat")

        for i in range(self.ground_stations):
            self.graph.add_node(f"GS-{i}", kind="ground")

        # Ring + cross-links for a simple constellation communication topology
        for i in range(self.satellites):
            self.graph.add_edge(f"SAT-{i}", f"SAT-{(i + 1) % self.satellites}")
            self.graph.add_edge(f"SAT-{i}", f"SAT-{(i + 3) % self.satellites}")

        # Ground attachment redundancy
        for i in range(self.ground_stations):
            sat_idx = (i * (self.satellites // self.ground_stations)) % self.satellites
            self.graph.add_edge(f"GS-{i}", f"SAT-{sat_idx}")
            self.graph.add_edge(f"GS-{i}", f"SAT-{(sat_idx + 1) % self.satellites}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def assign_link_profiles(self, scenario: ScenarioConfig) -> None:
        """
        Builds physical node states and assigns per-link profiles using
        simplified orbital mechanics and LOS Doppler.

        This replaces the old random Doppler model with:
            f_d = (v_r / c) * f_c
        """
        self._build_node_states(scenario)

        for u, v in self.graph.edges():
            state_u = self.node_states[u]
            state_v = self.node_states[v]

            rel_pos = _vec_sub(state_v.position_m, state_u.position_m)
            rel_vel = _vec_sub(state_v.velocity_mps, state_u.velocity_mps)

            distance_m = _norm(rel_pos)
            distance_km = distance_m / 1000.0

            los_unit = _unit(rel_pos)
            radial_velocity_mps = abs(_dot(rel_vel, los_unit))

            # Physical Doppler shift magnitude in Hz
            doppler_hz = abs((radial_velocity_mps / C_MPS) * scenario.carrier_frequency_hz)
            doppler_hz += scenario.additional_doppler_noise_hz

            is_ground_link = state_u.kind == "ground" or state_v.kind == "ground"

            if is_ground_link:
                jitter_low, jitter_high = scenario.ground_link_jitter_ms_range
                cap_low, cap_high = scenario.ground_link_capacity_mbps_range
                extra_loss_low, extra_loss_high = scenario.ground_extra_loss_range
            else:
                jitter_low, jitter_high = scenario.sat_link_jitter_ms_range
                cap_low, cap_high = scenario.intersat_link_capacity_mbps_range
                extra_loss_low, extra_loss_high = (0.0, 0.0)

            base_latency_ms = (distance_m / C_MPS) * 1000.0 * scenario.latency_scale
            jitter_ms = self.rng.uniform(jitter_low, jitter_high) * scenario.jitter_scale

            base_loss = self.rng.uniform(*scenario.base_link_loss_range)
            extra_loss = self.rng.uniform(extra_loss_low, extra_loss_high)
            doppler_loss = min(0.03, doppler_hz / 2.5e6)  # capped small physical impairment contribution

            loss_prob = min(
                0.30,
                (base_loss + extra_loss + doppler_loss + scenario.atmospheric_loss_bias) * scenario.loss_scale,
            )

            capacity_mbps = self.rng.uniform(cap_low, cap_high) / scenario.load_factor

            # Compatibility scalar for qkd.py
            doppler_factor = doppler_hz * scenario.doppler_penalty_scale

            elevation_deg = None
            if is_ground_link:
                ground_state = state_u if state_u.kind == "ground" else state_v
                sat_state = state_v if state_u.kind == "ground" else state_u
                elevation_deg = self._estimate_elevation_deg(ground_state, sat_state)

            self.graph[u][v]["profile"] = LinkProfile(
                distance_km=distance_km,
                base_latency_ms=base_latency_ms,
                jitter_ms=jitter_ms,
                loss_prob=loss_prob,
                doppler_factor=doppler_factor,
                doppler_hz=doppler_hz,
                radial_velocity_mps=radial_velocity_mps,
                capacity_mbps=capacity_mbps,
                elevation_deg=elevation_deg,
            )

    def shortest_path(self, src: str, dst: str) -> List[str]:
        return nx.shortest_path(self.graph, src, dst)

    def path_metrics(self, path: List[str]) -> Dict[str, float]:
        """
        Aggregates path metrics. Keeps old keys so experiments.py continues to work,
        while also adding real Doppler outputs for future extensions.
        """
        latency_ms = 0.0
        jitter_ms = 0.0
        loss_prob = 0.0
        doppler_penalty = 0.0
        doppler_hz_total = 0.0
        doppler_hz_peak = 0.0
        avg_radial_velocity_mps = 0.0
        elevation_samples = []

        bottleneck = math.inf
        hop_count = max(0, len(path) - 1)

        for a, b in zip(path[:-1], path[1:]):
            p: LinkProfile = self.graph[a][b]["profile"]

            latency_ms += p.base_latency_ms
            jitter_ms += p.jitter_ms
            loss_prob = 1 - (1 - loss_prob) * (1 - p.loss_prob)
            doppler_penalty += p.doppler_factor
            doppler_hz_total += p.doppler_hz
            doppler_hz_peak = max(doppler_hz_peak, p.doppler_hz)
            avg_radial_velocity_mps += p.radial_velocity_mps
            bottleneck = min(bottleneck, p.capacity_mbps)

            if p.elevation_deg is not None:
                elevation_samples.append(p.elevation_deg)

        if hop_count > 0:
            avg_radial_velocity_mps /= hop_count

        avg_elevation_deg = sum(elevation_samples) / len(elevation_samples) if elevation_samples else 0.0

        return {
            # Existing keys used by your project
            "path_hops": hop_count,
            "path_latency_ms": latency_ms,
            "path_jitter_ms": jitter_ms,
            "path_loss_prob": loss_prob,
            "path_doppler_penalty": doppler_penalty,
            "path_capacity_mbps": 0.0 if bottleneck is math.inf else bottleneck,

            # New physical metrics for future plots / papers
            "path_doppler_hz_total": doppler_hz_total,
            "path_doppler_hz_peak": doppler_hz_peak,
            "path_avg_radial_velocity_mps": avg_radial_velocity_mps,
            "path_avg_elevation_deg": avg_elevation_deg,
        }

    def random_ground_pair(self) -> Tuple[str, str]:
        nodes = [n for n, d in self.graph.nodes(data=True) if d["kind"] == "ground"]
        src, dst = self.rng.sample(nodes, 2)
        return src, dst

    # ------------------------------------------------------------------
    # Node state generation
    # ------------------------------------------------------------------

    def _build_node_states(self, scenario: ScenarioConfig) -> None:
        self.node_states = {}

        total_satellites = scenario.orbital_planes * scenario.satellites_per_plane
        if total_satellites != self.satellites:
            raise ValueError(
                f"Constellation mismatch: topology expects {self.satellites} satellites "
                f"but config defines {total_satellites}. "
                f"Set orbital_planes * satellites_per_plane = satellites."
            )

        earth_radius_m = scenario.earth_radius_km * 1000.0
        orbit_radius_m = (scenario.earth_radius_km + scenario.leo_altitude_km) * 1000.0

        # Circular orbit speed approximation
        orbital_speed_mps = math.sqrt(
            scenario.gravitational_mu_m3_s2 / orbit_radius_m
        )

        sat_counter = 0
        for plane in range(scenario.orbital_planes):
            raan_deg = plane * (360.0 / scenario.orbital_planes)

            for k in range(scenario.satellites_per_plane):
                true_anomaly_deg = k * (360.0 / scenario.satellites_per_plane)

                position_m, velocity_mps, lat_deg, lon_deg = self._satellite_state_from_orbit(
                    orbit_radius_m=orbit_radius_m,
                    orbital_speed_mps=orbital_speed_mps,
                    inclination_deg=53.0,          # realistic LEO-style inclination
                    raan_deg=raan_deg,
                    true_anomaly_deg=true_anomaly_deg,
                )

                name = f"SAT-{sat_counter}"
                self.node_states[name] = NodeState(
                    name=name,
                    kind="sat",
                    position_m=position_m,
                    velocity_mps=velocity_mps,
                    latitude_deg=lat_deg,
                    longitude_deg=lon_deg,
                    plane_id=plane,
                    sat_index_in_plane=k,
                )
                sat_counter += 1

        if len(scenario.ground_station_coords) != self.ground_stations:
            raise ValueError(
                f"Ground-station mismatch: topology expects {self.ground_stations} ground stations "
                f"but config defines {len(scenario.ground_station_coords)}."
            )

        for i, (_, lat_deg, lon_deg) in enumerate(scenario.ground_station_coords):
            position_m, velocity_mps = self._ground_state_from_latlon(
                lat_deg=lat_deg,
                lon_deg=lon_deg,
                earth_radius_m=earth_radius_m,
                earth_rotation_rad_s=scenario.earth_rotation_rad_s,
            )

            self.node_states[f"GS-{i}"] = NodeState(
                name=f"GS-{i}",
                kind="ground",
                position_m=position_m,
                velocity_mps=velocity_mps,
                latitude_deg=lat_deg,
                longitude_deg=lon_deg,
            )

    def _satellite_state_from_orbit(
        self,
        orbit_radius_m: float,
        orbital_speed_mps: float,
        inclination_deg: float,
        raan_deg: float,
        true_anomaly_deg: float,
    ) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], float, float]:
        """
        Simplified circular-orbit ECI-like state construction.
        Good enough for comparative Doppler modelling without full astrodynamics.
        """
        inc = math.radians(inclination_deg)
        raan = math.radians(raan_deg)
        ta = math.radians(true_anomaly_deg)

        # Orbital-plane coordinates
        x_orb = orbit_radius_m * math.cos(ta)
        y_orb = orbit_radius_m * math.sin(ta)
        z_orb = 0.0

        vx_orb = -orbital_speed_mps * math.sin(ta)
        vy_orb = orbital_speed_mps * math.cos(ta)
        vz_orb = 0.0

        # Rotate by inclination around x-axis
        x1 = x_orb
        y1 = y_orb * math.cos(inc) - z_orb * math.sin(inc)
        z1 = y_orb * math.sin(inc) + z_orb * math.cos(inc)

        vx1 = vx_orb
        vy1 = vy_orb * math.cos(inc) - vz_orb * math.sin(inc)
        vz1 = vy_orb * math.sin(inc) + vz_orb * math.cos(inc)

        # Rotate by RAAN around z-axis
        x = x1 * math.cos(raan) - y1 * math.sin(raan)
        y = x1 * math.sin(raan) + y1 * math.cos(raan)
        z = z1

        vx = vx1 * math.cos(raan) - vy1 * math.sin(raan)
        vy = vx1 * math.sin(raan) + vy1 * math.cos(raan)
        vz = vz1

        lat_deg = math.degrees(math.atan2(z, math.sqrt(x * x + y * y)))
        lon_deg = math.degrees(math.atan2(y, x))

        return (x, y, z), (vx, vy, vz), lat_deg, lon_deg

    def _ground_state_from_latlon(
        self,
        lat_deg: float,
        lon_deg: float,
        earth_radius_m: float,
        earth_rotation_rad_s: float,
    ) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        """
        Ground station ECEF-like position and Earth-rotation velocity approximation.
        """
        lat = math.radians(lat_deg)
        lon = math.radians(lon_deg)

        x = earth_radius_m * math.cos(lat) * math.cos(lon)
        y = earth_radius_m * math.cos(lat) * math.sin(lon)
        z = earth_radius_m * math.sin(lat)

        # v = omega x r   for Earth rotation around z-axis
        vx = -earth_rotation_rad_s * y
        vy = earth_rotation_rad_s * x
        vz = 0.0

        return (x, y, z), (vx, vy, vz)

    def _estimate_elevation_deg(self, ground: NodeState, sat: NodeState) -> float:
        """
        Approximate elevation angle of satellite as seen from ground station.
        """
        los = _vec_sub(sat.position_m, ground.position_m)
        los_unit = _unit(los)
        zenith_unit = _unit(ground.position_m)

        # elevation = 90 - zenith angle
        cos_zenith = max(-1.0, min(1.0, _dot(los_unit, zenith_unit)))
        zenith_angle_deg = math.degrees(math.acos(cos_zenith))
        elevation_deg = 90.0 - zenith_angle_deg
        return elevation_deg


# ----------------------------------------------------------------------
# Vector helpers
# ----------------------------------------------------------------------

def _vec_sub(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm(v: Tuple[float, float, float]) -> float:
    return math.sqrt(_dot(v, v))


def _unit(v: Tuple[float, float, float]) -> Tuple[float, float, float]:
    n = _norm(v)
    if n == 0:
        return (0.0, 0.0, 0.0)
    return (v[0] / n, v[1] / n, v[2] / n)