from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Tuple

import networkx as nx
import pandas as pd

from config import ScenarioConfig


C_MPS = 299_792_458.0


@dataclass
class NodeState:
    """
    Physical state of a node in Earth-fixed coordinates.
    Position is in meters and velocity is in meters/second.
    """
    name: str
    kind: str
    position_m: Tuple[float, float, float]
    velocity_mps: Tuple[float, float, float]
    latitude_deg: float
    longitude_deg: float
    altitude_km: float = 0.0
    plane_id: int = -1
    sat_index_in_plane: int = -1


@dataclass
class LinkProfile:
    distance_km: float
    base_latency_ms: float
    jitter_ms: float
    loss_prob: float
    doppler_factor: float
    doppler_hz: float
    signed_doppler_hz: float
    radial_velocity_mps: float
    capacity_mbps: float
    elevation_deg: float | None = None
    visible: bool = True


class LEONetwork:
    """
    LEO satellite communication topology with dynamic orbital motion.

    Important improvement:
    - Satellites are not fixed anymore.
    - At every time_s, latitude, longitude, velocity, elevation, range and Doppler
      are recalculated.
    - Ground stations are dynamically connected to the best visible satellites.
    """

    def __init__(self, satellites: int = 12, ground_stations: int = 3, seed: int = 42):
        self.rng = random.Random(seed)
        self.graph = nx.Graph()
        self.satellites = satellites
        self.ground_stations = ground_stations
        self.node_states: Dict[str, NodeState] = {}
        self._build_static_graph()

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def _build_static_graph(self) -> None:
        self.graph.clear()

        for i in range(self.satellites):
            self.graph.add_node(f"SAT-{i}", kind="sat")

        for i in range(self.ground_stations):
            self.graph.add_node(f"GS-{i}", kind="ground")

        # Ring + cross-links between satellites
        for i in range(self.satellites):
            self.graph.add_edge(f"SAT-{i}", f"SAT-{(i + 1) % self.satellites}")
            self.graph.add_edge(f"SAT-{i}", f"SAT-{(i + 3) % self.satellites}")

    def _refresh_dynamic_ground_edges(self, scenario: ScenarioConfig) -> None:
        """
        Remove old GS-SAT edges and connect each ground station to the best satellites
        according to elevation angle at the current time step.
        """
        to_remove = []
        for u, v in self.graph.edges():
            if u.startswith("GS-") or v.startswith("GS-"):
                to_remove.append((u, v))
        self.graph.remove_edges_from(to_remove)

        sat_names = [f"SAT-{i}" for i in range(self.satellites)]

        for gs_i in range(self.ground_stations):
            gs_name = f"GS-{gs_i}"
            gs_state = self.node_states[gs_name]

            candidates = []
            for sat_name in sat_names:
                sat_state = self.node_states[sat_name]
                elev = self._estimate_elevation_deg(gs_state, sat_state)
                candidates.append((elev, sat_name))

            candidates.sort(reverse=True, key=lambda x: x[0])

            visible = [item for item in candidates if item[0] >= scenario.min_elevation_deg]
            chosen = visible[: scenario.ground_links_per_station]

            # Fallback: keep graph connected even if no satellite is above mask angle.
            # The visible flag in LinkProfile will still show whether the pass is valid.
            if len(chosen) < scenario.ground_links_per_station:
                already = {sat for _, sat in chosen}
                for item in candidates:
                    if item[1] not in already:
                        chosen.append(item)
                    if len(chosen) >= scenario.ground_links_per_station:
                        break

            for _, sat_name in chosen:
                self.graph.add_edge(gs_name, sat_name)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def assign_link_profiles(self, scenario: ScenarioConfig, time_s: float = 0.0) -> None:
        """
        Rebuild node states and link profiles for a specific simulation time.
        """
        self._build_node_states(scenario, time_s=time_s)
        self._refresh_dynamic_ground_edges(scenario)

        for u, v in self.graph.edges():
            state_u = self.node_states[u]
            state_v = self.node_states[v]

            rel_pos = _vec_sub(state_v.position_m, state_u.position_m)
            rel_vel = _vec_sub(state_v.velocity_mps, state_u.velocity_mps)

            distance_m = _norm(rel_pos)
            distance_km = distance_m / 1000.0

            los_unit = _unit(rel_pos)
            signed_radial_velocity_mps = _dot(rel_vel, los_unit)
            radial_velocity_mps = abs(signed_radial_velocity_mps)

            signed_doppler_hz = (signed_radial_velocity_mps / C_MPS) * scenario.carrier_frequency_hz
            doppler_hz = abs(signed_doppler_hz) + scenario.additional_doppler_noise_hz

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
            doppler_loss = min(0.03, doppler_hz / 2.5e6)

            elevation_deg = None
            visible = True
            if is_ground_link:
                ground_state = state_u if state_u.kind == "ground" else state_v
                sat_state = state_v if state_u.kind == "ground" else state_u
                elevation_deg = self._estimate_elevation_deg(ground_state, sat_state)
                visible = elevation_deg >= scenario.min_elevation_deg

            visibility_loss = 0.0 if visible else 0.08
            loss_prob = min(
                0.45,
                (
                    base_loss
                    + extra_loss
                    + doppler_loss
                    + visibility_loss
                    + scenario.atmospheric_loss_bias
                )
                * scenario.loss_scale,
            )

            capacity_mbps = self.rng.uniform(cap_low, cap_high) / scenario.load_factor
            if is_ground_link and not visible:
                capacity_mbps *= 0.35

            doppler_factor = doppler_hz * scenario.doppler_penalty_scale

            self.graph[u][v]["profile"] = LinkProfile(
                distance_km=distance_km,
                base_latency_ms=base_latency_ms,
                jitter_ms=jitter_ms,
                loss_prob=loss_prob,
                doppler_factor=doppler_factor,
                doppler_hz=doppler_hz,
                signed_doppler_hz=signed_doppler_hz,
                radial_velocity_mps=radial_velocity_mps,
                capacity_mbps=capacity_mbps,
                elevation_deg=elevation_deg,
                visible=visible,
            )

    def shortest_path(self, src: str, dst: str) -> List[str]:
        return nx.shortest_path(self.graph, src, dst)

    def path_metrics(self, path: List[str]) -> Dict[str, float]:
        latency_ms = 0.0
        jitter_ms = 0.0
        loss_prob = 0.0
        doppler_penalty = 0.0
        doppler_hz_total = 0.0
        signed_doppler_hz_total = 0.0
        doppler_hz_peak = 0.0
        avg_radial_velocity_mps = 0.0
        elevation_samples = []
        visible_hops = 0
        bottleneck = math.inf
        hop_count = max(0, len(path) - 1)

        for a, b in zip(path[:-1], path[1:]):
            p: LinkProfile = self.graph[a][b]["profile"]
            latency_ms += p.base_latency_ms
            jitter_ms += p.jitter_ms
            loss_prob = 1 - (1 - loss_prob) * (1 - p.loss_prob)
            doppler_penalty += p.doppler_factor
            doppler_hz_total += p.doppler_hz
            signed_doppler_hz_total += p.signed_doppler_hz
            doppler_hz_peak = max(doppler_hz_peak, p.doppler_hz)
            avg_radial_velocity_mps += p.radial_velocity_mps
            bottleneck = min(bottleneck, p.capacity_mbps)

            if p.visible:
                visible_hops += 1
            if p.elevation_deg is not None:
                elevation_samples.append(p.elevation_deg)

        if hop_count > 0:
            avg_radial_velocity_mps /= hop_count

        avg_elevation_deg = sum(elevation_samples) / len(elevation_samples) if elevation_samples else 0.0
        visibility_ratio = visible_hops / hop_count if hop_count else 1.0

        return {
            "path_hops": hop_count,
            "path_latency_ms": latency_ms,
            "path_jitter_ms": jitter_ms,
            "path_loss_prob": loss_prob,
            "path_doppler_penalty": doppler_penalty,
            "path_capacity_mbps": 0.0 if bottleneck is math.inf else bottleneck,
            "path_doppler_hz_total": doppler_hz_total,
            "path_signed_doppler_hz_total": signed_doppler_hz_total,
            "path_doppler_hz_peak": doppler_hz_peak,
            "path_avg_radial_velocity_mps": avg_radial_velocity_mps,
            "path_avg_elevation_deg": avg_elevation_deg,
            "path_visibility_ratio": visibility_ratio,
        }

    def random_ground_pair(self) -> Tuple[str, str]:
        nodes = [n for n, d in self.graph.nodes(data=True) if d["kind"] == "ground"]
        return tuple(self.rng.sample(nodes, 2))

    def node_state_rows(self, time_s: float) -> List[dict]:
        rows = []
        for state in self.node_states.values():
            rows.append(
                {
                    "time_s": time_s,
                    "node": state.name,
                    "kind": state.kind,
                    "latitude_deg": state.latitude_deg,
                    "longitude_deg": state.longitude_deg,
                    "altitude_km": state.altitude_km,
                    "plane_id": state.plane_id,
                    "sat_index_in_plane": state.sat_index_in_plane,
                }
            )
        return rows

    def mobility_trace(self, scenario: ScenarioConfig) -> pd.DataFrame:
        """
        Generate a full time-series table of satellite/ground movement and link metrics.
        This is what you use to plot longitude/latitude ground tracks and Doppler over time.
        """
        rows: List[dict] = []

        for time_s in range(0, scenario.simulation_duration_s + 1, scenario.simulation_step_s):
            self.assign_link_profiles(scenario, time_s=float(time_s))

            # Node positions
            for row in self.node_state_rows(float(time_s)):
                rows.append({"record_type": "node", **row})

            # Ground-to-satellite link states
            for u, v, data in self.graph.edges(data=True):
                if not (u.startswith("GS-") or v.startswith("GS-")):
                    continue

                p: LinkProfile = data["profile"]
                gs = u if u.startswith("GS-") else v
                sat = v if u.startswith("GS-") else u
                sat_state = self.node_states[sat]
                gs_state = self.node_states[gs]

                rows.append(
                    {
                        "record_type": "link",
                        "time_s": float(time_s),
                        "node": sat,
                        "kind": "gs_sat_link",
                        "ground_station": gs,
                        "satellite": sat,
                        "latitude_deg": sat_state.latitude_deg,
                        "longitude_deg": sat_state.longitude_deg,
                        "altitude_km": sat_state.altitude_km,
                        "ground_latitude_deg": gs_state.latitude_deg,
                        "ground_longitude_deg": gs_state.longitude_deg,
                        "range_km": p.distance_km,
                        "elevation_deg": p.elevation_deg,
                        "visible": p.visible,
                        "radial_velocity_mps": p.radial_velocity_mps,
                        "signed_doppler_hz": p.signed_doppler_hz,
                        "doppler_hz": p.doppler_hz,
                        "latency_ms": p.base_latency_ms,
                        "loss_prob": p.loss_prob,
                        "capacity_mbps": p.capacity_mbps,
                    }
                )

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Node state generation
    # ------------------------------------------------------------------

    def _build_node_states(self, scenario: ScenarioConfig, time_s: float) -> None:
        self.node_states = {}

        total_satellites = scenario.orbital_planes * scenario.satellites_per_plane
        if total_satellites != self.satellites:
            raise ValueError(
                f"Constellation mismatch: topology expects {self.satellites} satellites but "
                f"config defines {total_satellites}. Set orbital_planes * satellites_per_plane = satellites."
            )

        earth_radius_m = scenario.earth_radius_km * 1000.0
        orbit_radius_m = (scenario.earth_radius_km + scenario.leo_altitude_km) * 1000.0
        orbital_speed_mps = math.sqrt(scenario.gravitational_mu_m3_s2 / orbit_radius_m)
        mean_motion_rad_s = math.sqrt(scenario.gravitational_mu_m3_s2 / (orbit_radius_m ** 3))

        sat_counter = 0
        for plane in range(scenario.orbital_planes):
            raan_deg = plane * (360.0 / scenario.orbital_planes)
            for k in range(scenario.satellites_per_plane):
                base_true_anomaly_deg = k * (360.0 / scenario.satellites_per_plane)
                true_anomaly_deg = base_true_anomaly_deg + math.degrees(mean_motion_rad_s * time_s)

                position_m, velocity_mps, lat_deg, lon_deg = self._satellite_state_from_orbit(
                    orbit_radius_m=orbit_radius_m,
                    orbital_speed_mps=orbital_speed_mps,
                    inclination_deg=scenario.orbital_inclination_deg,
                    raan_deg=raan_deg,
                    true_anomaly_deg=true_anomaly_deg,
                    earth_rotation_rad_s=scenario.earth_rotation_rad_s,
                    time_s=time_s,
                )

                name = f"SAT-{sat_counter}"
                self.node_states[name] = NodeState(
                    name=name,
                    kind="sat",
                    position_m=position_m,
                    velocity_mps=velocity_mps,
                    latitude_deg=lat_deg,
                    longitude_deg=lon_deg,
                    altitude_km=scenario.leo_altitude_km,
                    plane_id=plane,
                    sat_index_in_plane=k,
                )
                sat_counter += 1

        if len(scenario.ground_station_coords) != self.ground_stations:
            raise ValueError(
                f"Ground-station mismatch: topology expects {self.ground_stations} but "
                f"config defines {len(scenario.ground_station_coords)}."
            )

        for i, (_, lat_deg, lon_deg) in enumerate(scenario.ground_station_coords):
            position_m, velocity_mps = self._ground_state_from_latlon(
                lat_deg=lat_deg,
                lon_deg=lon_deg,
                earth_radius_m=earth_radius_m,
            )
            self.node_states[f"GS-{i}"] = NodeState(
                name=f"GS-{i}",
                kind="ground",
                position_m=position_m,
                velocity_mps=velocity_mps,
                latitude_deg=lat_deg,
                longitude_deg=lon_deg,
                altitude_km=0.0,
            )

    def _satellite_state_from_orbit(
        self,
        orbit_radius_m: float,
        orbital_speed_mps: float,
        inclination_deg: float,
        raan_deg: float,
        true_anomaly_deg: float,
        earth_rotation_rad_s: float,
        time_s: float,
    ) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], float, float]:
        """
        Circular orbit state converted into Earth-fixed coordinates.
        The Earth rotation term makes the satellite longitude change realistically
        instead of remaining fixed in an inertial frame.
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

        # Inclination rotation
        x1 = x_orb
        y1 = y_orb * math.cos(inc) - z_orb * math.sin(inc)
        z1 = y_orb * math.sin(inc) + z_orb * math.cos(inc)

        vx1 = vx_orb
        vy1 = vy_orb * math.cos(inc) - vz_orb * math.sin(inc)
        vz1 = vy_orb * math.sin(inc) + vz_orb * math.cos(inc)

        # RAAN rotation in inertial frame
        x_eci = x1 * math.cos(raan) - y1 * math.sin(raan)
        y_eci = x1 * math.sin(raan) + y1 * math.cos(raan)
        z_eci = z1

        vx_eci = vx1 * math.cos(raan) - vy1 * math.sin(raan)
        vy_eci = vx1 * math.sin(raan) + vy1 * math.cos(raan)
        vz_eci = vz1

        # Convert ECI -> Earth-fixed using Earth rotation angle theta
        theta = earth_rotation_rad_s * time_s
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        # r_ecef = Rz(-theta) r_eci
        x = cos_t * x_eci + sin_t * y_eci
        y = -sin_t * x_eci + cos_t * y_eci
        z = z_eci

        # v_ecef = Rz(-theta) * (v_eci - omega x r_eci)
        omega_cross_r = (-earth_rotation_rad_s * y_eci, earth_rotation_rad_s * x_eci, 0.0)
        vx_tmp = vx_eci - omega_cross_r[0]
        vy_tmp = vy_eci - omega_cross_r[1]
        vz_tmp = vz_eci

        vx = cos_t * vx_tmp + sin_t * vy_tmp
        vy = -sin_t * vx_tmp + cos_t * vy_tmp
        vz = vz_tmp

        lat_deg = math.degrees(math.atan2(z, math.sqrt(x * x + y * y)))
        lon_deg = _wrap_longitude(math.degrees(math.atan2(y, x)))

        return (x, y, z), (vx, vy, vz), lat_deg, lon_deg

    def _ground_state_from_latlon(
        self,
        lat_deg: float,
        lon_deg: float,
        earth_radius_m: float,
    ) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        # Earth-fixed ground station is stationary in ECEF.
        lat = math.radians(lat_deg)
        lon = math.radians(lon_deg)
        x = earth_radius_m * math.cos(lat) * math.cos(lon)
        y = earth_radius_m * math.cos(lat) * math.sin(lon)
        z = earth_radius_m * math.sin(lat)
        return (x, y, z), (0.0, 0.0, 0.0)

    def _estimate_elevation_deg(self, ground: NodeState, sat: NodeState) -> float:
        los = _vec_sub(sat.position_m, ground.position_m)
        los_unit = _unit(los)
        zenith_unit = _unit(ground.position_m)
        sin_elev = max(-1.0, min(1.0, _dot(los_unit, zenith_unit)))
        return math.degrees(math.asin(sin_elev))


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


def _wrap_longitude(lon_deg: float) -> float:
    return ((lon_deg + 180.0) % 360.0) - 180.0
