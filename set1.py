"""
Set 1 (Emissions) - Unified Module:
1. Basic Methods: Great-circle distance, Breguet cruise fuel burn + 3D grid,
   BFFM2 NOx, log-log nvPM mass/number, CO2 and SOx.
2. Advanced Methods: pycontrails Poll-Schumann (PSFlight), Emissions (NOx)
   and MEEM 2 for Boeing 737 MAX 8 (B38M) on STN -> BER.
3. Plotting & Mapping: Trajectory diagnostics and global 1 deg x 1 deg
   Cartopy fuel-burn maps (Fuelburn.png).
4. Monte Carlo Uncertainty Quantification: Matched Basic vs. Advanced sampling,
   paired difference statistics, variance shares and .dat reporting.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pycontrails import Flight
from pycontrails.models.emissions import Emissions
from pycontrails.models.ps_model import PSFlight


# ==============================================================================
# 1. CONFIGURATION DATACLASSES
# ==============================================================================

@dataclass
class MissionParameters:
    # Case & route metadata (Budget airline case: 737 MAX 8, STN -> BER, EUR)
    case_name: str = "budget"
    data_key: str = "EUR"
    aircraft_type: str = "Boeing 737 MAX 8"
    ps_aircraft_type: str = "B38M"
    engine_type: str = "CFM International LEAP-1B"
    num_engines: int = 2
    round_trips_per_day: int = 1
    days_per_year: float = 365.0
    load_factor: float = 0.99

    # Airport coordinates [deg] (STN: 51°53'06"N, 000°14'06"E; BER: 52°22'00"N, 013°30'12"E)
    origin_lat_deg: float = 51.0 + 53.0 / 60.0 + 6.0 / 3600.0
    origin_lon_deg: float = 0.0 + 14.0 / 60.0 + 6.0 / 3600.0
    dest_lat_deg: float = 52.0 + 22.0 / 60.0 + 0.0 / 3600.0
    dest_lon_deg: float = 13.0 + 30.0 / 60.0 + 12.0 / 3600.0

    # Aircraft & mission mass/performance parameters
    g_mps2: float = 9.80665               # Gravitational acceleration [m/s^2]
    m_empty_kg: float = 44_278.0          # Reference empty/OEW mass [kg]
    mtow_kg: float = 82_600.0             # Maximum takeoff weight [kg]
    max_fuel_kg: float = 20_700.0         # Fuel capacity [kg]
    seats: int = 178                      # Typical seating (12J + 166Y)
    pax_mass_kg: float = 100.0            # Standard passenger + baggage mass [kg]
    payload_kg: float | None = None       # If None, seats * load_factor * pax_mass_kg
    lift_to_drag: float = 18.0            # Estimated cruise L/D
    lhv_j_per_kg: float = 43.2e6          # Fuel lower heating value LHV [J/kg]
    eta_overall: float = 0.3              # Overall propulsive/thermal efficiency [-]

    # Cruise & flight atmospheric state [T_1, p_1, M_1, q]
    cruise_altitude_m: float = 11_277.6   # Cruise altitude [m] (~37,000 ft)
    cruise_mach: float = 0.79             # Cruise Mach number
    ambient_temp_k: float = 216.65        # T_1 [K] at ~11.28 km ISA
    ambient_pressure_pa: float = 21_381.0 # p_1 [Pa] at ~11.28 km ISA
    specific_humidity_kg_per_kg: float = 0.0063  # q [kg_H2O/kg_air]; reference 0.0063
    cruise_duration_s_override: float | None = None

    # Optional explicit total aircraft cruise fuel flow [kg/s]
    total_cruise_fuel_flow_kg_per_s: float | None = None

    # CO2 and SOx parameters
    ei_co2_kg_per_kg: float = 3.16        # [kg CO2 / kg fuel]
    ei_sox_kg_per_kg: float = 0.001176    # [kg SO2-eq / kg fuel]

    # CFM International LEAP-1B EEDB / LTO table (single engine: Takeoff, Climb-out, Approach, Idle)
    lto_fuel_flow_kg_per_s: np.ndarray = field(
        default_factory=lambda: np.array([1.014, 0.826, 0.273, 0.095], dtype=float)
    )
    lto_ei_nox_g_per_kg: np.ndarray = field(
        default_factory=lambda: np.array([55.26, 23.26, 11.59, 4.59], dtype=float)
    )
    lto_ei_co_g_per_kg: np.ndarray = field(
        default_factory=lambda: np.array([0.5, 1.0, 4.0, 15.0], dtype=float)
    )
    lto_ei_hc_g_per_kg: np.ndarray = field(
        default_factory=lambda: np.array([0.1, 0.2, 0.5, 2.0], dtype=float)
    )
    lto_ei_nvpm_mass_mg_per_kg: np.ndarray = field(
        default_factory=lambda: np.array([0.005, 0.005, 3.2, 0.2], dtype=float)
    )
    lto_ei_nvpm_num_per_kg: np.ndarray = field(
        default_factory=lambda: np.array([2.80e10, 2.62e10, 1.11e14, 2.00e13], dtype=float)
    )

    # 3D grid specification: 1 deg x 1 deg x 100 m
    lat_edges_deg: np.ndarray | None = None
    lon_edges_deg: np.ndarray | None = None
    alt_edges_m: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.payload_kg is None:
            self.payload_kg = float(self.seats) * float(self.load_factor) * float(self.pax_mass_kg)
        if self.lat_edges_deg is None:
            self.lat_edges_deg = np.arange(-90.0, 91.0, 1.0)
        if self.lon_edges_deg is None:
            self.lon_edges_deg = np.arange(-180.0, 181.0, 1.0)
        if self.alt_edges_m is None:
            self.alt_edges_m = np.arange(0.0, 20_100.0, 100.0)


@dataclass
class PycontrailsMEEMConfig:
    """Configuration wrapper for pycontrails MEEM 2 evaluation."""

    num_engines: int = 2
    combustor: str = "TAPS II"
    hydrogen_content_pct: float = 13.8

    @classmethod
    def from_mission_params(
        cls,
        params: MissionParameters,
        combustor: str = "TAPS II",
        hydrogen_content_pct: float = 13.8,
    ) -> "PycontrailsMEEMConfig":
        return cls(
            num_engines=int(params.num_engines),
            combustor=combustor,
            hydrogen_content_pct=float(hydrogen_content_pct),
        )


MEEMConfig = PycontrailsMEEMConfig


@dataclass
class MonteCarloConfig:
    """Configuration for matched Monte Carlo sampling across Basic & Advanced Set 1."""

    n_samples: int = 200
    seed: int = 42
    n_waypoints: int = 120

    # Shared operational & atmospheric perturbations
    mass_rel_sd: float = 0.04              # ~4% SD on initial/takeoff mass
    altitude_rel_sd: float = 0.015         # ~1.5% SD on cruise altitude
    mach_rel_sd: float = 0.012             # ~1.2% SD on cruise Mach
    temp_abs_sd_k: float = 2.0             # 2.0 K SD on cruise ambient temperature
    pressure_rel_sd: float = 0.02          # ~2% SD on cruise ambient pressure
    humidity_rel_sd: float = 0.25          # ~25% lognormal SD on specific humidity

    # Basic-only performance perturbations (Breguet L/D and overall efficiency)
    ld_rel_sd: float = 0.05                # ~5% SD on lift-to-drag ratio
    eta_rel_sd: float = 0.04               # ~4% SD on overall efficiency

    # Multiplicative lognormal emission-index uncertainties
    nox_ei_rel_sd: float = 0.15            # 15% lognormal SD on NOx EI
    nvpm_num_ei_rel_sd: float = 0.35       # 35% lognormal SD on nvPM number EI
    nvpm_mass_ei_rel_sd: float = 0.40      # 40% lognormal SD on nvPM mass EI
    hydrogen_content_abs_sd: float = 0.20  # Combustor hydrogen content [% wt] SD (MEEM 2)


COMPARED_METRICS: tuple[tuple[str, str, str], ...] = (
    ("fuel_kg", "cruise_annual_fuel_kg", "Annual cruise fuel burn [kg fuel/yr]"),
    ("co2_kg", "cruise_annual_co2_kg", "Annual cruise CO2 emissions [kg CO2/yr]"),
    ("nox_kg", "cruise_annual_nox_kg", "Annual cruise NOx emissions [kg NOx/yr]"),
    ("nvpm_num", "cruise_annual_nvpm_number", "Annual cruise nvPM particle number [#/yr]"),
    ("nvpm_mass_kg", "cruise_annual_nvpm_mass_kg", "Annual cruise nvPM mass [kg/yr]"),
)


# ==============================================================================
# 2. GEOMETRY & ATMOSPHERIC HELPERS
# ==============================================================================

def great_circle_distance_m(
    lat1_deg: float, lon1_deg: float, lat2_deg: float, lon2_deg: float
) -> float:
    """Great-circle distance d [m] on a spherical Earth (r = 6,371 km)."""
    r_earth_m = 6_371_000.0
    phi1, phi2 = np.deg2rad(lat1_deg), np.deg2rad(lat2_deg)
    dphi = np.deg2rad(lat2_deg - lat1_deg)
    dlambda = np.deg2rad(lon2_deg - lon1_deg)

    a = (
        np.sin(dphi / 2.0) ** 2
        + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    )
    return float(2.0 * r_earth_m * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def sample_great_circle_waypoints(
    lat1_deg: float,
    lon1_deg: float,
    lat2_deg: float,
    lon2_deg: float,
    n_points: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """Samples latitude and longitude waypoints along the great-circle track."""
    lat1, lon1 = np.deg2rad(lat1_deg), np.deg2rad(lon1_deg)
    lat2, lon2 = np.deg2rad(lat2_deg), np.deg2rad(lon2_deg)

    dphi = lat2 - lat1
    dlambda = lon2 - lon1
    a = np.sin(dphi / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlambda / 2.0) ** 2
    delta = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    if delta == 0.0:
        return np.full(n_points, lat1_deg), np.full(n_points, lon1_deg)

    fractions = np.linspace(0.0, 1.0, n_points)
    sin_delta = np.sin(delta)
    w_a = np.sin((1.0 - fractions) * delta) / sin_delta
    w_b = np.sin(fractions * delta) / sin_delta

    x = w_a * np.cos(lat1) * np.cos(lon1) + w_b * np.cos(lat2) * np.cos(lon2)
    y = w_a * np.cos(lat1) * np.sin(lon1) + w_b * np.cos(lat2) * np.sin(lon2)
    z = w_a * np.sin(lat1) + w_b * np.sin(lat2)

    lats_deg = np.rad2deg(np.arctan2(z, np.sqrt(x ** 2 + y ** 2)))
    lons_deg = np.rad2deg(np.arctan2(y, x))
    lons_deg = ((lons_deg + 180.0) % 360.0) - 180.0
    return lats_deg, lons_deg


def _isa_pressure_pa(
    altitude_m: np.ndarray,
    temperature_k: np.ndarray | None = None,
) -> np.ndarray:
    """Calculates ISA static air pressure [Pa] for troposphere and lower stratosphere."""
    alt = np.asarray(altitude_m, dtype=float)
    if temperature_k is None:
        temp = np.where(alt <= 11_000.0, 288.15 - 0.0065 * alt, 216.65)
    else:
        temp = np.asarray(temperature_k, dtype=float)
    tropo_p = 101_325.0 * np.power(np.maximum(temp / 288.15, 1e-12), 5.25588)
    p_11km = 101_325.0 * np.power(216.65 / 288.15, 5.25588)
    strato_p = p_11km * np.exp(-9.80665 * (alt - 11_000.0) / (287.05287 * 216.65))
    return np.where(alt <= 11_000.0, tropo_p, strato_p)


# ==============================================================================
# 3. SET 1 BASIC (BREGUET + 3D GRID + BFFM2 NOx & nvPM)
# ==============================================================================

def calc_breguet_fuel_and_grid_3d(params: MissionParameters) -> dict[str, Any]:
    """
    Computes great-circle distance d, Breguet cruise fuel burn:
        m_fuel = (m_empty + payload) * (exp(c * d) - 1),  c = g / ((L/D) * LHV * eta_overall)
    and grids annual cruise fuel onto 1 deg x 1 deg x 100 m.
    """
    dist_m = great_circle_distance_m(
        params.origin_lat_deg,
        params.origin_lon_deg,
        params.dest_lat_deg,
        params.dest_lon_deg,
    )
    denom = params.lift_to_drag * params.lhv_j_per_kg * params.eta_overall
    c_per_m = params.g_mps2 / max(denom, 1e-12)
    payload_kg = float(params.payload_kg or 0.0)
    fuel_one_way_kg = (params.m_empty_kg + payload_kg) * np.expm1(c_per_m * dist_m)

    gamma = 1.4
    r_air = 287.05
    speed_of_sound_mps = float(np.sqrt(gamma * r_air * params.ambient_temp_k))
    cruise_speed_mps = params.cruise_mach * speed_of_sound_mps

    if params.cruise_duration_s_override is not None:
        cruise_time_one_way_s = float(params.cruise_duration_s_override)
    else:
        cruise_time_one_way_s = dist_m / max(cruise_speed_mps, 1e-6)

    if params.total_cruise_fuel_flow_kg_per_s is not None:
        total_fuel_flow_kg_per_s = float(params.total_cruise_fuel_flow_kg_per_s)
    else:
        total_fuel_flow_kg_per_s = fuel_one_way_kg / max(cruise_time_one_way_s, 1e-6)

    per_engine_fuel_flow_kg_per_s = total_fuel_flow_kg_per_s / max(params.num_engines, 1)

    annual_one_way_flights = 2.0 * params.round_trips_per_day * params.days_per_year
    annual_fuel_kg = fuel_one_way_kg * annual_one_way_flights

    assert params.alt_edges_m is not None
    assert params.lat_edges_deg is not None
    assert params.lon_edges_deg is not None

    n_alt = len(params.alt_edges_m) - 1
    n_lat = len(params.lat_edges_deg) - 1
    n_lon = len(params.lon_edges_deg) - 1
    fuel_3d_kg = np.zeros((n_alt, n_lat, n_lon), dtype=float)

    alt_idx = int(np.searchsorted(params.alt_edges_m, params.cruise_altitude_m, side="right")) - 1
    alt_idx = int(np.clip(alt_idx, 0, n_alt - 1))

    lats, lons = sample_great_circle_waypoints(
        params.origin_lat_deg,
        params.origin_lon_deg,
        params.dest_lat_deg,
        params.dest_lon_deg,
        n_points=500,
    )
    lat_indices = np.clip(
        np.searchsorted(params.lat_edges_deg, lats, side="right") - 1, 0, n_lat - 1
    )
    lon_indices = np.clip(
        np.searchsorted(params.lon_edges_deg, lons, side="right") - 1, 0, n_lon - 1
    )

    np.add.at(fuel_3d_kg[alt_idx], (lat_indices, lon_indices), annual_fuel_kg / len(lats))

    return {
        "one_way_distance_km": float(dist_m / 1000.0),
        "breguet_c_per_km": float(c_per_m * 1000.0),
        "cruise_speed_mps": float(cruise_speed_mps),
        "cruise_time_one_way_hr": float(cruise_time_one_way_s / 3600.0),
        "fuel_one_way_kg": float(fuel_one_way_kg),
        "total_cruise_fuel_flow_kg_per_s": float(total_fuel_flow_kg_per_s),
        "per_engine_cruise_fuel_flow_kg_per_s": float(per_engine_fuel_flow_kg_per_s),
        "annual_fuel_kg": float(annual_fuel_kg),
        "fuel_3d_kg": fuel_3d_kg,
    }


def log_log_interp(
    x_query: float,
    x_table: np.ndarray,
    y_table: np.ndarray,
    extrapolate: bool = True,
) -> float:
    """Log-log interpolation (with optional linear extrapolation in log10-log10 space)."""
    x_q = max(float(x_query), 1e-12)
    x_arr = np.asarray(x_table, dtype=float)
    y_arr = np.asarray(y_table, dtype=float)

    valid = (x_arr > 0.0) & (y_arr > 0.0)
    if not np.any(valid):
        return 0.0

    order = np.argsort(x_arr[valid])
    lx = np.log10(x_arr[valid][order])
    ly = np.log10(y_arr[valid][order])
    lq = np.log10(x_q)

    if len(lx) == 1:
        return float(10.0 ** ly[0])

    if not extrapolate:
        lq_clamped = float(np.clip(lq, lx[0], lx[-1]))
        return float(10.0 ** float(np.interp(lq_clamped, lx, ly)))

    if lq <= lx[0]:
        slope = (ly[1] - ly[0]) / max(lx[1] - lx[0], 1e-12)
        val_log = ly[0] + slope * (lq - lx[0])
    elif lq >= lx[-1]:
        slope = (ly[-1] - ly[-2]) / max(lx[-1] - lx[-2], 1e-12)
        val_log = ly[-1] + slope * (lq - lx[-1])
    else:
        val_log = float(np.interp(lq, lx, ly))

    return float(10.0 ** val_log)


def calc_bffm2_nox_and_emissions(
    per_engine_fuel_flow_kg_per_s: float,
    annual_fuel_kg: float,
    params: MissionParameters,
) -> dict[str, float]:
    """
    BFFM2 NOx pipeline:
    1) theta_1 = T_1 / 288.15, delta_1 = p_1 / 101325
    2) m_dot_f_SL = m_dot_f_h * ((theta_1**3.8 * exp(0.2 * M_1**2)) / delta_1)
    3) Log-log interpolation of EEDB LTO NOx EI at m_dot_f_SL -> EI_SL
    4) EI_NOx_h = EI_NOx_SL * sqrt(delta_1**1.02 / theta_1**3.3) * exp(-19 * (q - 0.0063))
    """
    theta_1 = params.ambient_temp_k / 288.15
    delta_1 = params.ambient_pressure_pa / 101_325.0
    mach = params.cruise_mach

    m_dot_f_sl = per_engine_fuel_flow_kg_per_s * (
        ((theta_1 ** 3.8) * np.exp(0.2 * (mach ** 2))) / delta_1
    )

    ei_nox_sl_g_per_kg = log_log_interp(
        m_dot_f_sl, params.lto_fuel_flow_kg_per_s, params.lto_ei_nox_g_per_kg
    )

    humidity_term = float(np.exp(-19.0 * (params.specific_humidity_kg_per_kg - 0.0063)))
    flight_factor_nox = float(
        np.sqrt((delta_1 ** 1.02) / max(theta_1 ** 3.3, 1e-12)) * humidity_term
    )
    ei_nox_flight_g_per_kg = ei_nox_sl_g_per_kg * flight_factor_nox

    annual_nox_kg = annual_fuel_kg * (ei_nox_flight_g_per_kg / 1000.0)

    return {
        "theta_1": float(theta_1),
        "delta_1": float(delta_1),
        "m_dot_f_sl_kg_per_s": float(m_dot_f_sl),
        "ei_nox_sl_g_per_kg": float(ei_nox_sl_g_per_kg),
        "ei_nox_flight_g_per_kg": float(ei_nox_flight_g_per_kg),
        "annual_nox_kg": float(annual_nox_kg),
    }


def calc_nvpm_basic(
    m_dot_f_sl_kg_per_s: float,
    annual_fuel_kg: float,
    params: MissionParameters,
    extrapolate: bool = False,
) -> dict[str, float]:
    """
    Log-log interpolates nvPM mass and particle number EIs from the LTO table
    at sea-level equivalent fuel flow [kg/s] and computes annual nvPM totals.
    """
    ei_mass_mg_per_kg = log_log_interp(
        m_dot_f_sl_kg_per_s,
        params.lto_fuel_flow_kg_per_s,
        params.lto_ei_nvpm_mass_mg_per_kg,
        extrapolate=extrapolate,
    )
    ei_num_per_kg = log_log_interp(
        m_dot_f_sl_kg_per_s,
        params.lto_fuel_flow_kg_per_s,
        params.lto_ei_nvpm_num_per_kg,
        extrapolate=extrapolate,
    )

    annual_nvpm_mass_kg = annual_fuel_kg * (ei_mass_mg_per_kg * 1e-6)
    annual_nvpm_number = annual_fuel_kg * ei_num_per_kg

    return {
        "ei_nvpm_mass_mg_per_kg": float(ei_mass_mg_per_kg),
        "ei_nvpm_num_per_kg": float(ei_num_per_kg),
        "annual_nvpm_mass_kg": float(annual_nvpm_mass_kg),
        "annual_nvpm_number": float(annual_nvpm_number),
    }


def evaluate_set1_basic(params: MissionParameters) -> dict[str, Any]:
    """Runs Set 1 basic fuel burn (Breguet + 3D grid), BFFM2 NOx, nvPM, CO2 and SOx."""
    fuel_res = calc_breguet_fuel_and_grid_3d(params)
    annual_fuel_kg = fuel_res["annual_fuel_kg"]
    per_eng_ff = fuel_res["per_engine_cruise_fuel_flow_kg_per_s"]

    nox_res = calc_bffm2_nox_and_emissions(per_eng_ff, annual_fuel_kg, params)
    nvpm_res = calc_nvpm_basic(
        nox_res["m_dot_f_sl_kg_per_s"], annual_fuel_kg, params
    )

    annual_co2_kg = annual_fuel_kg * params.ei_co2_kg_per_kg
    annual_sox_kg = annual_fuel_kg * params.ei_sox_kg_per_kg

    return {
        **fuel_res,
        **nox_res,
        **nvpm_res,
        "annual_co2_kg": float(annual_co2_kg),
        "annual_sox_kg": float(annual_sox_kg),
    }


# ==============================================================================
# 4. SET 1 ADVANCED (pycontrails PSFlight + Emissions + MEEM 2)
# ==============================================================================

def _build_trajectory_dataframe(
    params: MissionParameters,
    n_waypoints: int = 200,
    climb_fraction: float = 0.10,
    descent_fraction: float = 0.10,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Builds trajectory DataFrame, segment durations dt_s [s], cruise mask and pressure [Pa]."""
    total_dist_m = great_circle_distance_m(
        params.origin_lat_deg,
        params.origin_lon_deg,
        params.dest_lat_deg,
        params.dest_lon_deg,
    )
    lats, lons = sample_great_circle_waypoints(
        params.origin_lat_deg,
        params.origin_lon_deg,
        params.dest_lat_deg,
        params.dest_lon_deg,
        n_points=n_waypoints,
    )

    s_norm = np.linspace(0.0, 1.0, n_waypoints)
    dist_m = s_norm * total_dist_m

    alt_m = np.full(n_waypoints, params.cruise_altitude_m, dtype=float)
    climb_mask = s_norm < climb_fraction
    descent_mask = s_norm > (1.0 - descent_fraction)
    is_cruise = ~climb_mask & ~descent_mask

    if np.any(climb_mask):
        alt_m[climb_mask] = params.cruise_altitude_m * (
            s_norm[climb_mask] / max(climb_fraction, 1e-6)
        )
    if np.any(descent_mask):
        alt_m[descent_mask] = params.cruise_altitude_m * (
            (1.0 - s_norm[descent_mask]) / max(descent_fraction, 1e-6)
        )

    alt_frac = np.clip(alt_m / max(params.cruise_altitude_m, 1.0), 0.0, 1.0)
    mach = 0.35 + (params.cruise_mach - 0.35) * np.sqrt(alt_frac)
    temp_k = np.where(alt_m <= 11_000.0, 288.15 - 0.0065 * alt_m, 216.65)
    pressure_pa = _isa_pressure_pa(alt_m, temp_k)
    tas_mps = mach * np.sqrt(1.4 * 287.05287 * temp_k)

    dt_s_arr = np.zeros(n_waypoints, dtype=float)
    for i in range(n_waypoints - 1):
        ds_m = max(dist_m[i + 1] - dist_m[i], 1.0)
        v_mid = max(0.5 * (tas_mps[i] + tas_mps[i + 1]), 1.0)
        dt_s_arr[i] = ds_m / v_mid

    t0 = datetime(2026, 6, 15, 8, 0, 0, tzinfo=timezone.utc)
    cum_s = np.concatenate([[0.0], np.cumsum(dt_s_arr[:-1])])
    times = [t0 + timedelta(seconds=float(sec)) for sec in cum_s]

    df = pd.DataFrame(
        {
            "longitude": lons,
            "latitude": lats,
            "altitude": alt_m,
            "time": pd.to_datetime(times),
            "air_temperature": temp_k,
            "true_airspeed": tas_mps,
        }
    )
    return df, dt_s_arr, is_cruise, pressure_pa


def evaluate_set1_pycontrails(
    params: MissionParameters,
    ac_type: str | None = None,
    n_waypoints: int = 180,
    initial_mass_kg: float | None = None,
) -> dict[str, Any]:
    """
    Evaluates full-flight performance, fuel burn, 3D gridding and NOx using
    pycontrails PSFlight and Emissions directly.
    """
    resolved_ac = ac_type or params.ps_aircraft_type
    df, dt_s, is_cruise, pressure_pa = _build_trajectory_dataframe(
        params=params,
        n_waypoints=n_waypoints,
    )

    payload_kg = float(params.payload_kg or 0.0)
    tow_kg = (
        float(initial_mass_kg)
        if initial_mass_kg is not None
        else min(params.m_empty_kg + payload_kg + params.max_fuel_kg * 0.45, params.mtow_kg)
    )

    flight_id = f"{params.case_name}_STN_BER"
    ps_params: dict[str, Any] = {}
    default_fields = getattr(PSFlight.default_params, "__dataclass_fields__", {})
    if "initial_mass" in default_fields:
        ps_params["initial_mass"] = tow_kg

    flight = Flight(data=df, aircraft_type=resolved_ac, attrs={"flight_id": flight_id})
    ps_model = PSFlight(params=ps_params) if ps_params else PSFlight()
    ps_out = ps_model.eval(flight).dataframe

    ff_kg_s = np.maximum(np.asarray(ps_out["fuel_flow"], dtype=float), 0.0)
    masses_kg = np.asarray(ps_out["aircraft_mass"], dtype=float)
    seg_fuel_kg = np.zeros(len(ff_kg_s), dtype=float)
    seg_fuel_kg[:-1] = 0.5 * (ff_kg_s[:-1] + ff_kg_s[1:]) * dt_s[:-1]

    cruise_seg_mask = is_cruise[:-1] & is_cruise[1:]
    cruise_seg_fuel_kg = np.where(cruise_seg_mask, seg_fuel_kg[:-1], 0.0)

    fuel_one_way_kg = float(np.sum(seg_fuel_kg[:-1]))
    cruise_fuel_one_way_kg = float(np.sum(cruise_seg_fuel_kg))

    annual_flights = 2.0 * params.round_trips_per_day * params.days_per_year
    annual_fuel_kg = fuel_one_way_kg * annual_flights
    cruise_annual_fuel_kg = cruise_fuel_one_way_kg * annual_flights
    cruise_annual_co2_kg = cruise_annual_fuel_kg * params.ei_co2_kg_per_kg

    assert params.alt_edges_m is not None
    assert params.lat_edges_deg is not None
    assert params.lon_edges_deg is not None

    n_alt = len(params.alt_edges_m) - 1
    n_lat = len(params.lat_edges_deg) - 1
    n_lon = len(params.lon_edges_deg) - 1
    fuel_3d_kg = np.zeros((n_alt, n_lat, n_lon), dtype=float)

    alt_m = np.asarray(df["altitude"], dtype=float)
    lats = np.asarray(df["latitude"], dtype=float)
    lons = np.asarray(df["longitude"], dtype=float)

    alt_idx = np.clip(
        np.searchsorted(params.alt_edges_m, alt_m[:-1], side="right") - 1, 0, n_alt - 1
    )
    lat_idx = np.clip(
        np.searchsorted(params.lat_edges_deg, lats[:-1], side="right") - 1, 0, n_lat - 1
    )
    lon_idx = np.clip(
        np.searchsorted(params.lon_edges_deg, lons[:-1], side="right") - 1, 0, n_lon - 1
    )
    np.add.at(fuel_3d_kg, (alt_idx, lat_idx, lon_idx), cruise_seg_fuel_kg * annual_flights)

    q_kg_per_kg = float(getattr(params, "specific_humidity_kg_per_kg", 5e-5))
    em_df = ps_out.assign(
        fuel_flow=ff_kg_s,
        specific_humidity=np.full(len(ff_kg_s), q_kg_per_kg, dtype=float),
    )
    em_flight = Flight(data=em_df, aircraft_type=resolved_ac, attrs={"flight_id": flight_id})
    em_out = Emissions().eval(em_flight).dataframe

    # pycontrails nox_ei is in kg NOx / kg fuel; convert to g/kg for reporting
    ei_nox_kg_per_kg = np.asarray(em_out["nox_ei"], dtype=float)
    ei_nox_g_per_kg = ei_nox_kg_per_kg * 1000.0

    seg_nox_kg = np.zeros(len(ff_kg_s), dtype=float)
    seg_nox_kg[:-1] = (
        0.5 * (ff_kg_s[:-1] * ei_nox_kg_per_kg[:-1] + ff_kg_s[1:] * ei_nox_kg_per_kg[1:])
        * dt_s[:-1]
    )

    cruise_nox_one_way_kg = float(np.sum(seg_nox_kg[:-1][cruise_seg_mask]))
    cruise_annual_nox_kg = cruise_nox_one_way_kg * annual_flights
    cruise_weighted_ei_nox = (
        (cruise_nox_one_way_kg * 1000.0 / cruise_fuel_one_way_kg)
        if cruise_fuel_one_way_kg > 0.0
        else float(np.mean(ei_nox_g_per_kg))
    )

    total_dist_m = great_circle_distance_m(
        params.origin_lat_deg,
        params.origin_lon_deg,
        params.dest_lat_deg,
        params.dest_lon_deg,
    )

    temp_k_arr = np.asarray(df["air_temperature"], dtype=float)
    tas_arr = np.asarray(df["true_airspeed"], dtype=float)

    return {
        "ps_aircraft_type": resolved_ac,
        "nox_source": "pycontrails.models.emissions.Emissions[nox_ei * 1000]",
        "distance_km": float(total_dist_m / 1000.0),
        "flight_time_hr": float(np.sum(dt_s[:-1]) / 3600.0),
        "initial_mass_kg": float(masses_kg[0]),
        "final_mass_kg": float(masses_kg[-1]),
        "mean_fuel_flow_kg_s": float(np.mean(ff_kg_s)),
        "fuel_one_way_kg": fuel_one_way_kg,
        "annual_fuel_kg": float(annual_fuel_kg),
        "is_cruise_mask": is_cruise,
        "cruise_fuel_one_way_kg": cruise_fuel_one_way_kg,
        "cruise_annual_fuel_kg": float(cruise_annual_fuel_kg),
        "cruise_annual_co2_kg": float(cruise_annual_co2_kg),
        "cruise_nox_one_way_kg": cruise_nox_one_way_kg,
        "cruise_annual_nox_kg": float(cruise_annual_nox_kg),
        "cruise_weighted_ei_nox_g_per_kg": float(cruise_weighted_ei_nox),
        "ei_nox_trajectory_g_per_kg": ei_nox_g_per_kg,
        "fuel_3d_kg": fuel_3d_kg,
        "altitudes_m": alt_m,
        "latitudes_deg": lats,
        "longitudes_deg": lons,
        "air_temperature_k": temp_k_arr,
        "air_pressure_pa": pressure_pa,
        "masses_kg": masses_kg,
        "fuel_flows_kg_s": ff_kg_s,
        "segment_fuel_kg": seg_fuel_kg,
        "segment_dt_s": dt_s,
        "mach_profile": tas_arr / np.sqrt(1.4 * 287.05287 * temp_k_arr),
        "tas_mps": tas_arr,
    }


def evaluate_meem_along_trajectory(
    adv_out: dict[str, Any],
    params: MissionParameters,
    cfg: PycontrailsMEEMConfig | None = None,
    debug: bool = False,
) -> dict[str, Any]:
    """
    Evaluates cruise annual nvPM mass [kg/yr] and particle number [#/yr] along the
    trajectory using pycontrails Emissions(params={"use_meem": True}).
    """
    _ = cfg or PycontrailsMEEMConfig.from_mission_params(params)

    lons = np.asarray(adv_out["longitudes_deg"], dtype=float)
    lats = np.asarray(adv_out["latitudes_deg"], dtype=float)
    alts = np.asarray(adv_out["altitudes_m"], dtype=float)
    dt_s = np.asarray(adv_out["segment_dt_s"], dtype=float)
    is_cruise = np.asarray(adv_out["is_cruise_mask"], dtype=bool)
    tas_mps = np.asarray(adv_out["tas_mps"], dtype=float)
    air_temp_k = np.asarray(adv_out["air_temperature_k"], dtype=float)

    if "air_pressure_pa" in adv_out and adv_out["air_pressure_pa"] is not None:
        air_pressure_pa = np.asarray(adv_out["air_pressure_pa"], dtype=float)
    else:
        air_pressure_pa = _isa_pressure_pa(alts)

    n_pts = len(alts)
    cum_s = np.concatenate([[0.0], np.cumsum(dt_s[:-1])])
    t0 = pd.Timestamp("2026-06-15T08:00:00Z")
    times = t0 + pd.to_timedelta(cum_s, unit="s")

    df = pd.DataFrame(
        {
            "longitude": lons,
            "latitude": lats,
            "altitude": alts,
            "time": times,
            "air_temperature": air_temp_k,
            "air_pressure": air_pressure_pa,
            "true_airspeed": tas_mps,
            "specific_humidity": np.full(n_pts, float(params.specific_humidity_kg_per_kg)),
        }
    )
    if "masses_kg" in adv_out and adv_out["masses_kg"] is not None:
        df["aircraft_mass"] = np.asarray(adv_out["masses_kg"], dtype=float)
    if "fuel_flows_kg_s" in adv_out and adv_out["fuel_flows_kg_s"] is not None:
        df["fuel_flow"] = np.asarray(adv_out["fuel_flows_kg_s"], dtype=float)

    flight_id = f"{params.case_name}_STN_BER"
    flight = Flight(
        data=df,
        aircraft_type=params.ps_aircraft_type,
        attrs={"flight_id": flight_id},
    )

    if "fuel_flow" not in flight.dataframe.columns or "aircraft_mass" not in flight.dataframe.columns:
        flight = PSFlight().eval(flight)

    em_model = Emissions(params={"use_meem": True})
    em_flight = em_model.eval(flight)
    out_df = em_flight.dataframe

    ff_aircraft = np.asarray(out_df["fuel_flow"], dtype=float)

    # pycontrails nvpm_ei_m is in [kg nvPM / kg fuel]; convert to [mg / kg fuel] for reporting
    ei_m_kg_per_kg = np.maximum(np.asarray(out_df["nvpm_ei_m"], dtype=float), 0.0)
    ei_mass_mg_kg = ei_m_kg_per_kg * 1e6
    ei_num_per_kg = np.maximum(np.asarray(out_df["nvpm_ei_n"], dtype=float), 0.0)

    seg_mass_kg = np.zeros(n_pts - 1, dtype=float)
    seg_num = np.zeros(n_pts - 1, dtype=float)
    for i in range(n_pts - 1):
        m_dot_mid = 0.5 * (ff_aircraft[i] + ff_aircraft[i + 1])
        ei_m_mid = 0.5 * (ei_m_kg_per_kg[i] + ei_m_kg_per_kg[i + 1])
        ei_n_mid = 0.5 * (ei_num_per_kg[i] + ei_num_per_kg[i + 1])
        seg_mass_kg[i] = m_dot_mid * ei_m_mid * dt_s[i]
        seg_num[i] = m_dot_mid * ei_n_mid * dt_s[i]

    cruise_seg = is_cruise[:-1] & is_cruise[1:]
    cruise_nvpm_mass_one_way_kg = float(np.sum(seg_mass_kg[cruise_seg]))
    cruise_nvpm_num_one_way = float(np.sum(seg_num[cruise_seg]))

    annual_flights = 2.0 * params.round_trips_per_day * params.days_per_year
    cruise_annual_nvpm_mass_kg = cruise_nvpm_mass_one_way_kg * annual_flights
    cruise_annual_nvpm_number = cruise_nvpm_num_one_way * annual_flights

    cruise_fuel_one_way_kg = float(adv_out.get("cruise_fuel_one_way_kg", 0.0))
    mean_cruise_ei_mass = (
        (cruise_nvpm_mass_one_way_kg * 1e6 / cruise_fuel_one_way_kg)
        if cruise_fuel_one_way_kg > 0.0
        else float(np.mean(ei_mass_mg_kg))
    )
    mean_cruise_ei_num = (
        (cruise_nvpm_num_one_way / cruise_fuel_one_way_kg)
        if cruise_fuel_one_way_kg > 0.0
        else float(np.mean(ei_num_per_kg))
    )

    meem_source = (
        f"pycontrails Emissions(use_meem=True) "
        f"[{em_flight.attrs.get('nvpm_data_source', 'MEEM2')}, "
        f"engine={em_flight.attrs.get('engine_uid_used', 'unknown')}]"
    )

    if debug and np.any(is_cruise):
        c_m = ei_mass_mg_kg[is_cruise]
        c_n = ei_num_per_kg[is_cruise]
        print(f"[MEEM2] source: {meem_source}")
        print(f"[MEEM2] Cruise mass annual [kg/yr]: {cruise_annual_nvpm_mass_kg:.6e}")
        print(
            "[MEEM2] Cruise EI mass [mg/kg] min/mean/max:",
            np.nanmin(c_m),
            np.nanmean(c_m),
            np.nanmax(c_m),
        )
        print(
            "[MEEM2] Cruise EI num [#/kg] min/mean/max:",
            np.nanmin(c_n),
            np.nanmean(c_n),
            np.nanmax(c_n),
        )

    return {
        "meem_source": meem_source,
        "cruise_nvpm_mass_one_way_kg": cruise_nvpm_mass_one_way_kg,
        "cruise_nvpm_num_one_way": cruise_nvpm_num_one_way,
        "cruise_annual_nvpm_mass_kg": float(cruise_annual_nvpm_mass_kg),
        "cruise_annual_nvpm_number": float(cruise_annual_nvpm_number),
        "cruise_weighted_ei_nvpm_mass_mg_per_kg": float(mean_cruise_ei_mass),
        "cruise_weighted_ei_nvpm_num_per_kg": float(mean_cruise_ei_num),
        "ei_nvpm_mass_trajectory_mg_per_kg": ei_mass_mg_kg,
        "ei_nvpm_num_trajectory_per_kg": ei_num_per_kg,
    }


# ==============================================================================
# 5. PLOTTING & CARTOPY GLOBAL FUEL-BURN MAPS
# ==============================================================================

def plot_pycontrails_flight_diagnostics(
    adv_out: dict[str, Any],
    output_dir: Path = Path("Results_Advanced"),
) -> None:
    """Generates trajectory/altitude and mass/fuel-flow diagnostic plots in output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)

    lons = np.asarray(adv_out["longitudes_deg"], dtype=float)
    lats = np.asarray(adv_out["latitudes_deg"], dtype=float)
    alts_m = np.asarray(adv_out["altitudes_m"], dtype=float)
    masses_kg = np.asarray(adv_out["masses_kg"], dtype=float)
    fuel_flows = np.asarray(adv_out["fuel_flows_kg_s"], dtype=float)

    total_hr = float(adv_out.get("flight_time_hr", 1.0))
    elapsed_hr = np.linspace(0.0, total_hr, len(alts_m))
    dist_km = np.linspace(0.0, float(adv_out.get("distance_km", 1.0)), len(alts_m))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    ax1.plot(lons, lats, linewidth=2)
    ax1.scatter([lons[0], lons[-1]], [lats[0], lats[-1]], zorder=5)
    ax1.set_xlabel("Longitude [deg]")
    ax1.set_ylabel("Latitude [deg]")
    ax1.set_title("Horizontal Trajectory (STN -> BER)")
    ax1.grid(True, alpha=0.3)

    ax2.plot(elapsed_hr, alts_m / 1000.0, linewidth=2)
    ax2.set_xlabel("Elapsed Flight Time [hr]")
    ax2.set_ylabel("Altitude [km]")
    ax2.set_title("Vertical Altitude Profile")
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "trajectory_and_altitude.png", dpi=300)
    plt.close(fig)

    fig, (ax3, ax4) = plt.subplots(1, 2, figsize=(12, 4.2))
    ax3.plot(dist_km, masses_kg / 1000.0, linewidth=2)
    ax3.set_xlabel("Distance Along Route [km]")
    ax3.set_ylabel("Aircraft Mass [t]")
    ax3.set_title("Aircraft Mass Evolution (737 MAX 8)")
    ax3.grid(True, alpha=0.3)

    ax4.plot(dist_km, fuel_flows, linewidth=2)
    ax4.set_xlabel("Distance Along Route [km]")
    ax4.set_ylabel("Total Fuel Flow [kg/s]")
    ax4.set_title("Fuel Flow Over Trajectory")
    ax4.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "mass_and_fuel_flow.png", dpi=300)
    plt.close(fig)


def grid_cell_area_km2(
    lat_edges_deg: np.ndarray,
    lon_edges_deg: np.ndarray,
    r_earth_km: float = 6_371.0,
) -> np.ndarray:
    """Computes surface area [km^2] of each (lat, lon) grid cell on a sphere."""
    lat_rad = np.deg2rad(np.asarray(lat_edges_deg, dtype=float))
    lon_rad = np.deg2rad(np.asarray(lon_edges_deg, dtype=float))

    d_sin_lat = np.sin(lat_rad[1:]) - np.sin(lat_rad[:-1])  # (n_lat,)
    d_lon = np.diff(lon_rad)                                # (n_lon,)
    return (r_earth_km ** 2) * np.outer(d_sin_lat, d_lon)


def plot_global_fuelburn_map(
    results: dict[str, object],
    params: MissionParameters,
    output_path: Path,
    title: str = "Total Annual Cruise Fuel Burned (1° × 1° Grid)",
) -> None:
    """
    Plots total fuel burned per 1° x 1° cell [kg km^-2] on a global Cartopy map
    and saves it to output_path (e.g., Results_Basic/Fuelburn.png).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    assert params.lat_edges_deg is not None
    assert params.lon_edges_deg is not None

    fuel_3d_kg = np.asarray(results["fuel_3d_kg"], dtype=float)
    fuel_2d_kg = np.sum(fuel_3d_kg, axis=0)  # (n_lat, n_lon) in [kg]

    area_km2 = grid_cell_area_km2(params.lat_edges_deg, params.lon_edges_deg)
    fuel_density_kg_km2 = fuel_2d_kg / np.maximum(area_km2, 1e-12)

    masked_fuel = np.ma.masked_less_equal(fuel_density_kg_km2, 0.0)

    fig = plt.figure(figsize=(13, 6.2))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_global()

    ax.add_feature(cfeature.LAND, facecolor="#f2f2f2", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#ffffff", zorder=0)
    ax.coastlines(resolution="110m", linewidth=0.7, color="#333333", zorder=2)
    ax.add_feature(cfeature.BORDERS, linewidth=0.4, edgecolor="#666666", zorder=2)

    gl = ax.gridlines(draw_labels=True, linewidth=0.4, color="gray", alpha=0.5, linestyle="--")
    gl.top_labels = False
    gl.right_labels = False

    if masked_fuel.count() > 0:
        vmin = float(masked_fuel.min())
        vmax = float(masked_fuel.max())
        norm = (
            mcolors.LogNorm(vmin=vmin, vmax=vmax)
            if vmax / max(vmin, 1e-12) > 20.0
            else mcolors.Normalize(vmin=0.0, vmax=vmax)
        )
        mesh = ax.pcolormesh(
            params.lon_edges_deg,
            params.lat_edges_deg,
            masked_fuel,
            transform=ccrs.PlateCarree(),
            cmap="inferno_r",
            norm=norm,
            zorder=3,
        )
        cbar = plt.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.06, shrink=0.78)
        cbar.set_label(r"Total Fuel Burned [$\mathrm{kg\,km^{-2}\,yr^{-1}}$]")

    ax.scatter(
        [params.origin_lon_deg, params.dest_lon_deg],
        [params.origin_lat_deg, params.dest_lat_deg],
        color="cyan",
        edgecolor="black",
        s=35,
        transform=ccrs.PlateCarree(),
        zorder=4,
    )

    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


# ==============================================================================
# 6. MONTE CARLO UNCERTAINTY QUANTIFICATION & COMPARISON
# ==============================================================================

def _summarize_samples(samples: np.ndarray) -> dict[str, float]:
    """Computes mean, SD, CV, 5th/50th/95th percentiles, and 90% CI width."""
    arr = np.asarray(samples, dtype=float)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    p05, p50, p95 = [float(v) for v in np.percentile(arr, [5.0, 50.0, 95.0])]
    cv_val = float(std_val / abs(mean_val)) if abs(mean_val) > 1e-30 else 0.0
    return {
        "mean": mean_val,
        "std": std_val,
        "cv": cv_val,
        "p05": p05,
        "median": p50,
        "p95": p95,
        "ci90_width": float(p95 - p05),
    }


def _first_order_variance_shares(
    input_matrix: dict[str, np.ndarray],
    output_vector: np.ndarray,
) -> dict[str, float]:
    """Normalised squared-correlation (r^2) shares across sampled inputs."""
    y = np.asarray(output_vector, dtype=float)
    if float(np.var(y)) <= 1e-30:
        return {k: 0.0 for k in input_matrix}

    raw_shares: dict[str, float] = {}
    for name, x in input_matrix.items():
        x_arr = np.asarray(x, dtype=float)
        if float(np.std(x_arr)) <= 1e-30:
            raw_shares[name] = 0.0
            continue
        corr = float(np.corrcoef(x_arr, y)[0, 1])
        raw_shares[name] = corr ** 2 if np.isfinite(corr) else 0.0

    total_r2 = sum(raw_shares.values())
    if total_r2 > 0.0:
        return {k: float(v / total_r2) for k, v in raw_shares.items()}
    return {k: 0.0 for k in input_matrix}


def _compare_pair(
    basic_samples: np.ndarray,
    adv_samples: np.ndarray,
) -> dict[str, float]:
    """Compares Advanced vs. Basic Monte Carlo distributions and paired differences."""
    b = np.asarray(basic_samples, dtype=float)
    a = np.asarray(adv_samples, dtype=float)
    diff = a - b

    b_stats = _summarize_samples(b)
    a_stats = _summarize_samples(a)
    d_stats = _summarize_samples(diff)

    denom_mean = abs(b_stats["mean"])
    rel_mean_shift = (
        float((a_stats["mean"] - b_stats["mean"]) / denom_mean)
        if denom_mean > 1e-30
        else 0.0
    )
    denom_med = abs(b_stats["median"])
    rel_median_shift = (
        float((a_stats["median"] - b_stats["median"]) / denom_med)
        if denom_med > 1e-30
        else 0.0
    )
    width_ratio = (
        float(a_stats["ci90_width"] / b_stats["ci90_width"])
        if b_stats["ci90_width"] > 1e-30
        else 0.0
    )
    cv_ratio = (
        float(a_stats["cv"] / b_stats["cv"])
        if b_stats["cv"] > 1e-30
        else 0.0
    )

    return {
        "basic_mean": b_stats["mean"],
        "adv_mean": a_stats["mean"],
        "rel_mean_shift": rel_mean_shift,
        "basic_median": b_stats["median"],
        "adv_median": a_stats["median"],
        "rel_median_shift": rel_median_shift,
        "basic_ci90_width": b_stats["ci90_width"],
        "adv_ci90_width": a_stats["ci90_width"],
        "ci90_width_ratio": width_ratio,
        "basic_cv": b_stats["cv"],
        "adv_cv": a_stats["cv"],
        "cv_ratio": cv_ratio,
        "diff_mean": d_stats["mean"],
        "diff_std": d_stats["std"],
        "diff_p05": d_stats["p05"],
        "diff_median": d_stats["median"],
        "diff_p95": d_stats["p95"],
    }


def run_monte_carlo_comparison(
    params: MissionParameters,
    base_meem_cfg: PycontrailsMEEMConfig | None = None,
    mc_cfg: MonteCarloConfig | None = None,
) -> dict[str, Any]:
    """
    Runs matched Monte Carlo uncertainty quantification for both Set 1 Basic
    and Set 1 Advanced (pycontrails PSFlight + Emissions + MEEM 2) and
    computes comparative uncertainty and model-shift metrics.
    """
    cfg = mc_cfg or MonteCarloConfig()
    rng = np.random.default_rng(cfg.seed)
    n = int(cfg.n_samples)

    base_payload = float(params.payload_kg or 0.0)
    base_tow = min(
        params.m_empty_kg + base_payload + params.max_fuel_kg * 0.45,
        params.mtow_kg,
    )

    init_mass_draws = np.clip(
        base_tow * rng.normal(1.0, cfg.mass_rel_sd, size=n),
        params.m_empty_kg + base_payload + 500.0,
        params.mtow_kg,
    )
    alt_draws = np.clip(
        params.cruise_altitude_m * rng.normal(1.0, cfg.altitude_rel_sd, size=n),
        7_000.0,
        13_500.0,
    )
    mach_draws = np.clip(
        params.cruise_mach * rng.normal(1.0, cfg.mach_rel_sd, size=n),
        0.65,
        0.86,
    )
    temp_draws = np.clip(
        params.ambient_temp_k + rng.normal(0.0, cfg.temp_abs_sd_k, size=n),
        190.0,
        250.0,
    )
    pres_draws = np.clip(
        params.ambient_pressure_pa * rng.normal(1.0, cfg.pressure_rel_sd, size=n),
        10_000.0,
        45_000.0,
    )
    hum_draws = np.clip(
        params.specific_humidity_kg_per_kg
        * np.exp(rng.normal(0.0, cfg.humidity_rel_sd, size=n)),
        1e-6,
        0.02,
    )

    ld_draws = np.clip(
        params.lift_to_drag * rng.normal(1.0, cfg.ld_rel_sd, size=n),
        8.0,
        26.0,
    )
    eta_draws = np.clip(
        params.eta_overall * rng.normal(1.0, cfg.eta_rel_sd, size=n),
        0.15,
        0.50,
    )

    nox_factor_draws = np.exp(rng.normal(0.0, cfg.nox_ei_rel_sd, size=n))
    nvpm_num_factor_draws = np.exp(rng.normal(0.0, cfg.nvpm_num_ei_rel_sd, size=n))
    nvpm_mass_factor_draws = np.exp(rng.normal(0.0, cfg.nvpm_mass_ei_rel_sd, size=n))

    base_h2 = (
        base_meem_cfg.hydrogen_content_pct
        if base_meem_cfg is not None
        else 13.8
    )
    h2_draws = np.clip(
        base_h2 + rng.normal(0.0, cfg.hydrogen_content_abs_sd, size=n),
        12.5,
        15.0,
    )

    b_fuel = np.empty(n, dtype=float)
    b_co2 = np.empty(n, dtype=float)
    b_nox = np.empty(n, dtype=float)
    b_nvpm_num = np.empty(n, dtype=float)
    b_nvpm_mass = np.empty(n, dtype=float)

    a_fuel = np.empty(n, dtype=float)
    a_co2 = np.empty(n, dtype=float)
    a_nox = np.empty(n, dtype=float)
    a_nvpm_num = np.empty(n, dtype=float)
    a_nvpm_mass = np.empty(n, dtype=float)

    for i in range(n):
        p_i = deepcopy(params)
        p_i.cruise_altitude_m = float(alt_draws[i])
        p_i.cruise_mach = float(mach_draws[i])
        p_i.ambient_temp_k = float(temp_draws[i])
        p_i.ambient_pressure_pa = float(pres_draws[i])
        p_i.specific_humidity_kg_per_kg = float(hum_draws[i])

        # 1) Basic model draw
        p_basic = deepcopy(p_i)
        p_basic.lift_to_drag = float(ld_draws[i])
        p_basic.eta_overall = float(eta_draws[i])
        p_basic.m_empty_kg = max(float(init_mass_draws[i]) - base_payload, 1_000.0)

        basic_i = evaluate_set1_basic(p_basic)
        b_fuel[i] = float(basic_i["annual_fuel_kg"])
        b_co2[i] = float(basic_i["annual_co2_kg"])
        b_nox[i] = float(basic_i["annual_nox_kg"]) * float(nox_factor_draws[i])
        b_nvpm_num[i] = float(basic_i["annual_nvpm_number"]) * float(
            nvpm_num_factor_draws[i]
        )
        b_nvpm_mass[i] = float(basic_i["annual_nvpm_mass_kg"]) * float(
            nvpm_mass_factor_draws[i]
        )

        # 2) Advanced model draw (pycontrails PS + Emissions + MEEM 2)
        adv_i = evaluate_set1_pycontrails(
            params=p_i,
            ac_type=p_i.ps_aircraft_type,
            n_waypoints=cfg.n_waypoints,
            initial_mass_kg=float(init_mass_draws[i]),
        )
        meem_cfg_i = (
            deepcopy(base_meem_cfg)
            if base_meem_cfg is not None
            else PycontrailsMEEMConfig.from_mission_params(p_i)
        )
        meem_cfg_i.hydrogen_content_pct = float(h2_draws[i])
        meem_i = evaluate_meem_along_trajectory(
            adv_out=adv_i,
            params=p_i,
            cfg=meem_cfg_i,
        )

        a_fuel[i] = float(adv_i["cruise_annual_fuel_kg"])
        a_co2[i] = float(adv_i["cruise_annual_co2_kg"])
        a_nox[i] = float(adv_i["cruise_annual_nox_kg"]) * float(nox_factor_draws[i])
        a_nvpm_num[i] = float(meem_i["cruise_annual_nvpm_number"]) * float(
            nvpm_num_factor_draws[i]
        )
        a_nvpm_mass[i] = float(meem_i["cruise_annual_nvpm_mass_kg"]) * float(
            nvpm_mass_factor_draws[i]
        )

    basic_inputs = {
        "initial_mass_kg": init_mass_draws,
        "cruise_altitude_m": alt_draws,
        "cruise_mach": mach_draws,
        "ambient_temp_k": temp_draws,
        "ambient_pressure_pa": pres_draws,
        "specific_humidity_kg_per_kg": hum_draws,
        "lift_to_drag": ld_draws,
        "eta_overall": eta_draws,
        "nox_ei_factor": nox_factor_draws,
        "nvpm_num_ei_factor": nvpm_num_factor_draws,
        "nvpm_mass_ei_factor": nvpm_mass_factor_draws,
    }
    adv_inputs = {
        "initial_mass_kg": init_mass_draws,
        "cruise_altitude_m": alt_draws,
        "cruise_mach": mach_draws,
        "ambient_temp_k": temp_draws,
        "ambient_pressure_pa": pres_draws,
        "specific_humidity_kg_per_kg": hum_draws,
        "nox_ei_factor": nox_factor_draws,
        "nvpm_num_ei_factor": nvpm_num_factor_draws,
        "nvpm_mass_ei_factor": nvpm_mass_factor_draws,
        "hydrogen_content_pct": h2_draws,
    }

    basic_summaries = {
        "annual_fuel_kg": _summarize_samples(b_fuel),
        "annual_co2_kg": _summarize_samples(b_co2),
        "annual_nox_kg": _summarize_samples(b_nox),
        "annual_nvpm_number": _summarize_samples(b_nvpm_num),
        "annual_nvpm_mass_kg": _summarize_samples(b_nvpm_mass),
    }
    adv_summaries = {
        "cruise_annual_fuel_kg": _summarize_samples(a_fuel),
        "cruise_annual_co2_kg": _summarize_samples(a_co2),
        "cruise_annual_nox_kg": _summarize_samples(a_nox),
        "cruise_annual_nvpm_number": _summarize_samples(a_nvpm_num),
        "cruise_annual_nvpm_mass_kg": _summarize_samples(a_nvpm_mass),
    }

    basic_shares = {
        "annual_fuel_kg": _first_order_variance_shares(basic_inputs, b_fuel),
        "annual_nox_kg": _first_order_variance_shares(basic_inputs, b_nox),
        "annual_nvpm_number": _first_order_variance_shares(basic_inputs, b_nvpm_num),
        "annual_nvpm_mass_kg": _first_order_variance_shares(basic_inputs, b_nvpm_mass),
    }
    adv_shares = {
        "cruise_annual_fuel_kg": _first_order_variance_shares(adv_inputs, a_fuel),
        "cruise_annual_nox_kg": _first_order_variance_shares(adv_inputs, a_nox),
        "cruise_annual_nvpm_number": _first_order_variance_shares(adv_inputs, a_nvpm_num),
        "cruise_annual_nvpm_mass_kg": _first_order_variance_shares(adv_inputs, a_nvpm_mass),
    }

    paired_arrays = {
        "fuel_kg": (b_fuel, a_fuel),
        "co2_kg": (b_co2, a_co2),
        "nox_kg": (b_nox, a_nox),
        "nvpm_num": (b_nvpm_num, a_nvpm_num),
        "nvpm_mass_kg": (b_nvpm_mass, a_nvpm_mass),
    }
    comparison = {
        short_name: _compare_pair(*paired_arrays[short_name])
        for short_name, _, _ in COMPARED_METRICS
    }

    return {
        "mc_n_samples": n,
        "mc_seed": int(cfg.seed),
        "basic_mc_summaries": basic_summaries,
        "adv_mc_summaries": adv_summaries,
        "basic_mc_variance_shares": basic_shares,
        "adv_mc_variance_shares": adv_shares,
        "mc_comparison": comparison,
        "basic_mc_samples": {
            "annual_fuel_kg": b_fuel,
            "annual_co2_kg": b_co2,
            "annual_nox_kg": b_nox,
            "annual_nvpm_number": b_nvpm_num,
            "annual_nvpm_mass_kg": b_nvpm_mass,
        },
        "adv_mc_samples": {
            "cruise_annual_fuel_kg": a_fuel,
            "cruise_annual_co2_kg": a_co2,
            "cruise_annual_nox_kg": a_nox,
            "cruise_annual_nvpm_number": a_nvpm_num,
            "cruise_annual_nvpm_mass_kg": a_nvpm_mass,
        },
        "basic_mc_fuel_mean_kg_yr": basic_summaries["annual_fuel_kg"]["mean"],
        "basic_mc_fuel_ci90_kg_yr": basic_summaries["annual_fuel_kg"]["ci90_width"],
        "adv_mc_fuel_mean_kg_yr": adv_summaries["cruise_annual_fuel_kg"]["mean"],
        "adv_mc_fuel_ci90_kg_yr": adv_summaries["cruise_annual_fuel_kg"]["ci90_width"],
        "mc_fuel_rel_mean_shift": comparison["fuel_kg"]["rel_mean_shift"],
        "mc_fuel_ci90_width_ratio": comparison["fuel_kg"]["ci90_width_ratio"],
        "basic_mc_nox_mean_kg_yr": basic_summaries["annual_nox_kg"]["mean"],
        "adv_mc_nox_mean_kg_yr": adv_summaries["cruise_annual_nox_kg"]["mean"],
        "mc_nox_rel_mean_shift": comparison["nox_kg"]["rel_mean_shift"],
        "mc_nox_ci90_width_ratio": comparison["nox_kg"]["ci90_width_ratio"],
        "basic_mc_nvpm_num_mean_yr": basic_summaries["annual_nvpm_number"]["mean"],
        "adv_mc_nvpm_num_mean_yr": adv_summaries["cruise_annual_nvpm_number"]["mean"],
        "mc_nvpm_num_rel_mean_shift": comparison["nvpm_num"]["rel_mean_shift"],
        "mc_nvpm_num_ci90_width_ratio": comparison["nvpm_num"]["ci90_width_ratio"],
        "basic_mc_nvpm_mass_mean_kg_yr": basic_summaries["annual_nvpm_mass_kg"]["mean"],
        "adv_mc_nvpm_mass_mean_kg_yr": adv_summaries["cruise_annual_nvpm_mass_kg"]["mean"],
        "mc_nvpm_mass_rel_mean_shift": comparison["nvpm_mass_kg"]["rel_mean_shift"],
        "mc_nvpm_mass_ci90_width_ratio": comparison["nvpm_mass_kg"]["ci90_width_ratio"],
    }


def write_monte_carlo_comparison_report(
    output_path: Path,
    mc_out: dict[str, Any],
) -> None:
    """Writes a human-readable Basic vs. Advanced Monte Carlo comparison report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    b_sum: dict[str, dict[str, float]] = mc_out["basic_mc_summaries"]
    a_sum: dict[str, dict[str, float]] = mc_out["adv_mc_summaries"]
    b_sh: dict[str, dict[str, float]] = mc_out["basic_mc_variance_shares"]
    a_sh: dict[str, dict[str, float]] = mc_out["adv_mc_variance_shares"]
    comp: dict[str, dict[str, float]] = mc_out["mc_comparison"]

    with output_path.open("w", encoding="utf-8") as f:
        f.write(
            f"# QAEI Coursework - Set 1 Monte Carlo Uncertainty Comparison "
            f"(N={mc_out['mc_n_samples']}, seed={mc_out['mc_seed']})\n"
        )

        for short_name, adv_key, title in COMPARED_METRICS:
            basic_key = adv_key.replace("cruise_", "")
            bs = b_sum[basic_key]
            as_ = a_sum[adv_key]
            cs = comp[short_name]

            f.write(f"\n=== {title} ===\n")
            f.write(
                f"  Basic    | mean={bs['mean']:.6e}, std={bs['std']:.6e}, "
                f"p05={bs['p05']:.6e}, p50={bs['median']:.6e}, p95={bs['p95']:.6e}, "
                f"CI90={bs['ci90_width']:.6e}, CV={bs['cv']:.4f}\n"
            )
            f.write(
                f"  Advanced | mean={as_['mean']:.6e}, std={as_['std']:.6e}, "
                f"p05={as_['p05']:.6e}, p50={as_['median']:.6e}, p95={as_['p95']:.6e}, "
                f"CI90={as_['ci90_width']:.6e}, CV={as_['cv']:.4f}\n"
            )
            f.write(
                f"  Shift/Spread | rel_mean_shift={cs['rel_mean_shift']:+.2%}, "
                f"rel_median_shift={cs['rel_median_shift']:+.2%}, "
                f"CI90_ratio(Adv/Basic)={cs['ci90_width_ratio']:.4f}, "
                f"CV_ratio(Adv/Basic)={cs['cv_ratio']:.4f}\n"
            )
            f.write(
                f"  Paired Diff (Adv - Basic) | mean={cs['diff_mean']:+.6e}, "
                f"std={cs['diff_std']:.6e}, p05={cs['diff_p05']:+.6e}, "
                f"p50={cs['diff_median']:+.6e}, p95={cs['diff_p95']:+.6e}\n"
            )

            if basic_key in b_sh:
                top_b = sorted(b_sh[basic_key].items(), key=lambda kv: kv[1], reverse=True)[:3]
                f.write(
                    "  Top Basic drivers (norm r^2): "
                    + ", ".join(f"{k}={v:.1%}" for k, v in top_b)
                    + "\n"
                )
            if adv_key in a_sh:
                top_a = sorted(a_sh[adv_key].items(), key=lambda kv: kv[1], reverse=True)[:3]
                f.write(
                    "  Top Advanced drivers (norm r^2): "
                    + ", ".join(f"{k}={v:.1%}" for k, v in top_a)
                    + "\n"
                )


def write_monte_carlo_dat(
    output_path: Path,
    mc_out: dict[str, Any],
) -> None:
    """Writes Monte Carlo uncertainty summaries and variance-share diagnostics to a .dat file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    b_sum: dict[str, dict[str, float]] = mc_out["basic_mc_summaries"]
    a_sum: dict[str, dict[str, float]] = mc_out["adv_mc_summaries"]
    b_sh: dict[str, dict[str, float]] = mc_out["basic_mc_variance_shares"]
    a_sh: dict[str, dict[str, float]] = mc_out["adv_mc_variance_shares"]
    comp: dict[str, dict[str, float]] = mc_out["mc_comparison"]

    with output_path.open("w", encoding="utf-8") as f:
        f.write(
            f"# QAEI Coursework - Set 1 Monte Carlo Outputs "
            f"(N={mc_out['mc_n_samples']}, seed={mc_out['mc_seed']})\n"
        )

        for short_name, adv_key, title in COMPARED_METRICS:
            basic_key = adv_key.replace("cruise_", "")
            bs = b_sum[basic_key]
            as_ = a_sum[adv_key]
            cs = comp[short_name]

            f.write(f"\n[{title}]\n")
            f.write(f"  basic_mean:           {bs['mean']:.6e}\n")
            f.write(f"  basic_std:            {bs['std']:.6e}\n")
            f.write(f"  basic_p05:            {bs['p05']:.6e}\n")
            f.write(f"  basic_median:         {bs['median']:.6e}\n")
            f.write(f"  basic_p95:            {bs['p95']:.6e}\n")
            f.write(f"  basic_ci90_width:     {bs['ci90_width']:.6e}\n")
            f.write(f"  basic_cv:             {bs['cv']:.6e}\n")

            f.write(f"  adv_mean:             {as_['mean']:.6e}\n")
            f.write(f"  adv_std:              {as_['std']:.6e}\n")
            f.write(f"  adv_p05:              {as_['p05']:.6e}\n")
            f.write(f"  adv_median:           {as_['median']:.6e}\n")
            f.write(f"  adv_p95:              {as_['p95']:.6e}\n")
            f.write(f"  adv_ci90_width:       {as_['ci90_width']:.6e}\n")
            f.write(f"  adv_cv:               {as_['cv']:.6e}\n")

            f.write(f"  rel_mean_shift:       {cs['rel_mean_shift']:+.6e}\n")
            f.write(f"  rel_median_shift:     {cs['rel_median_shift']:+.6e}\n")
            f.write(f"  ci90_width_ratio:     {cs['ci90_width_ratio']:.6e}\n")
            f.write(f"  cv_ratio:             {cs['cv_ratio']:.6e}\n")
            f.write(f"  paired_diff_mean:     {cs['diff_mean']:+.6e}\n")
            f.write(f"  paired_diff_std:      {cs['diff_std']:.6e}\n")
            f.write(f"  paired_diff_p05:      {cs['diff_p05']:+.6e}\n")
            f.write(f"  paired_diff_median:   {cs['diff_median']:+.6e}\n")
            f.write(f"  paired_diff_p95:      {cs['diff_p95']:+.6e}\n")

            if basic_key in b_sh:
                for driver, share in sorted(
                    b_sh[basic_key].items(), key=lambda kv: kv[1], reverse=True
                ):
                    f.write(f"  basic_driver_{driver}: {share:.6e}\n")

            if adv_key in a_sh:
                for driver, share in sorted(
                    a_sh[adv_key].items(), key=lambda kv: kv[1], reverse=True
                ):
                    f.write(f"  adv_driver_{driver}:   {share:.6e}\n")