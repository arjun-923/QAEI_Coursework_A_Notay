"""
Set 4 (Impact & Valuation) - Data-driven Basic Method (QAEI Tutorial 4).

Derives population, Earth surface area, and gridded surface pollutant
perturbations directly from Population_2015_c48.nc and GC_Output/*.npz,
combined with Set 1 emissions and Set 3 contrail energy forcing.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr


# Physical & reference constants
SIMULATED_NOX_KG = 28.1e6          # Reference GEOS-Chem annual NOx [kg NO2/yr]
MOLAR_MASS_N = 14.0067             # g/mol
MOLAR_MASS_NO2 = 46.0055           # g/mol
SECONDS_PER_YEAR = 365.25 * 86400.0


@dataclass
class ImpactParameters:
    """External epidemiological, climate-metric and valuation constants."""

    # --- Demographic & epidemiology (30+ adult population) ---
    # Used only if Population_2015_c48.nc contains total population rather than 30+
    pop_30plus_fraction: float = 5.3 / 8.2  # ~0.6463 (Tutorial 4 ratio)

    # PM2.5: 1% all-cause mortality increase per 1 ug/m^3; baseline 0.7%/yr
    pm25_rr_per_ugm3: float = 1.01
    pm25_baseline_incidence: float = 0.007  # yr^-1

    # Ozone: 14% respiratory mortality increase per 10 ppbv; baseline 490/million/yr
    o3_rr_per_10ppbv: float = 1.14
    o3_baseline_incidence: float = 490.0e-6  # yr^-1

    # --- Climate metrics (Lee et al., 2021; GWP100) ---
    gwp100_nox_per_kg_n: float = 114.0             # -> 34.71 kg CO2eq / kg NO2
    agwp100_co2_w_m2_yr_per_kg: float = 8.80e-14   # W m^-2 yr (kg CO2)^-1
    contrail_efficacy: float = 0.42                # ERF / RF

    # --- Valuation (USD_2024 baseline from Tutorial 4) ---
    vsl_us_2006_usd: float = 7.4e6
    us_gdp_pc_ratio_2024_vs_2006: float = 1.874
    us_gdp_deflator_ratio_2024_vs_2006: float = 1.49
    vsl_income_elasticity: float = 0.7
    vsl_override_usd: float | None = 17.1e6
    scc_usd_per_tco2: float = 226.0

    # --- Fuel economics (IATA Jet-A1 benchmark) ---
    jet_fuel_price_usd_per_tonne: float = 1152.88  # Conventional Jet-A1 [USD/t]
    fuel_cost_multiplier: float = 1.0              # 1.0 for BAU, 2.0 for SAF

    # --- Output currency ---
    currency: str = "USD"
    fx_rate_from_usd: float = 1.0  # e.g., ~0.79 for GBP, ~0.92 for EUR


def _find_gc_file(data_dir: Path, *candidates: str) -> Path:
    """Locate a GC_Output data file cleanly under data_dir/GC_Output (with fallbacks)."""
    script_dir = Path(__file__).resolve().parent
    search_roots = [
        data_dir / "GC_Output",
        data_dir,
        script_dir / "GC_Output",
        script_dir,
    ]
    for root in search_roots:
        for name in candidates:
            path = root / name
            if path.exists():
                return path
    raise FileNotFoundError(
        f"Could not find any of {candidates} in {[str(r) for r in search_roots]}"
    )


def load_population_30plus_grid(
    data_dir: Path,
    cfg: ImpactParameters,
    cs_area: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    """
    Loads gridded headcount population ('pop') from Population_2015_c48.nc
    and scales by cfg.pop_30plus_fraction for the 30+ adult population.
    """
    pop_path = _find_gc_file(data_dir, "Population_2015_c48.nc")
    with xr.open_dataset(pop_path) as ds:
        if "pop" in ds.data_vars:
            total_grid = np.squeeze(np.asarray(ds["pop"].values, dtype=float))
        elif "pop_per_m2" in ds.data_vars and cs_area is not None:
            total_grid = (
                np.squeeze(np.asarray(ds["pop_per_m2"].values, dtype=float)) * cs_area
            )
        else:
            first_var = list(ds.data_vars)[0]
            total_grid = np.squeeze(np.asarray(ds[first_var].values, dtype=float))

    pop_30plus_grid = total_grid * cfg.pop_30plus_fraction
    total_pop = float(np.nansum(total_grid))
    total_pop_30plus = float(np.nansum(pop_30plus_grid))
    return pop_30plus_grid, total_pop, total_pop_30plus


def load_gc_surface_and_area(
    data_dir: Path,
    annual_nox_kg: float,
    airline: str = "EUR",
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Loads scaled surface delta_O3 [ppbv], delta_PM2.5 [ug/m^3] and
    total Earth surface area [m^2] from GC_Output .npz archives.
    """
    scale_factor = annual_nox_kg / SIMULATED_NOX_KG
    airline_low = airline.lower()

    base_path = _find_gc_file(data_dir, "base_data_v2.npz", "baseline.npz", "BASELINE.npz")
    case_path = _find_gc_file(
        data_dir,
        f"{airline_low}_data_v2.npz",
        f"{airline}_data_v2.npz",
        f"{airline}.npz",
        f"{airline_low}.npz",
    )

    with np.load(base_path) as base, np.load(case_path) as case:
        cs_area = np.asarray(case["cs_area"], dtype=float)
        earth_area_m2 = float(np.nansum(cs_area))

        # Surface O3 is stored in mol/mol -> convert to ppbv (* 1e9)
        delta_o3_ppbv = (
            np.asarray(case["mean_sfc_O3"], dtype=float)
            - np.asarray(base["mean_sfc_O3"], dtype=float)
        ) * scale_factor * 1e9

        # Surface PM2.5 is stored in ug/m^3
        delta_pm25_ugm3 = (
            np.asarray(case["mean_sfc_PM"], dtype=float)
            - np.asarray(base["mean_sfc_PM"], dtype=float)
        ) * scale_factor

    return np.squeeze(delta_o3_ppbv), np.squeeze(delta_pm25_ugm3), earth_area_m2


def pm25_to_morts_gridded(
    delta_pm25_ugm3_grid: np.ndarray,
    pop_30plus_grid: np.ndarray,
    cfg: ImpactParameters,
) -> float:
    """Integrates annual global PM2.5 premature mortalities cell-by-cell on the C48 grid."""
    beta_pm = math.log(cfg.pm25_rr_per_ugm3)
    valid = np.isfinite(delta_pm25_ugm3_grid) & np.isfinite(pop_30plus_grid)
    cell_morts = (
        pop_30plus_grid[valid]
        * cfg.pm25_baseline_incidence
        * np.expm1(beta_pm * delta_pm25_ugm3_grid[valid])
    )
    return float(np.sum(cell_morts))


def o3_to_morts_gridded(
    delta_o3_ppbv_grid: np.ndarray,
    pop_30plus_grid: np.ndarray,
    cfg: ImpactParameters,
) -> float:
    """Integrates annual global surface O3 respiratory mortalities cell-by-cell on the C48 grid."""
    beta_o3 = math.log(cfg.o3_rr_per_10ppbv) / 10.0
    valid = np.isfinite(delta_o3_ppbv_grid) & np.isfinite(pop_30plus_grid)
    cell_morts = (
        pop_30plus_grid[valid]
        * cfg.o3_baseline_incidence
        * np.expm1(beta_o3 * delta_o3_ppbv_grid[valid])
    )
    return float(np.sum(cell_morts))


def calc_us_vsl(cfg: ImpactParameters) -> float:
    """Returns US Value of a Statistical Life in target-year USD."""
    if cfg.vsl_override_usd is not None:
        return float(cfg.vsl_override_usd)
    return (
        cfg.vsl_us_2006_usd
        * (cfg.us_gdp_pc_ratio_2024_vs_2006 ** cfg.vsl_income_elasticity)
        * cfg.us_gdp_deflator_ratio_2024_vs_2006
    )


def nox_to_tco2eq(annual_nox_kg: float, cfg: ImpactParameters) -> float:
    """Converts annual cruise NOx [kg NO2/yr] to tCO2_eq using Lee et al. GWP100."""
    gwp100_per_kg_no2 = cfg.gwp100_nox_per_kg_n * (MOLAR_MASS_N / MOLAR_MASS_NO2)
    return (annual_nox_kg * gwp100_per_kg_no2) / 1000.0


def contrail_ef_to_tco2eq(
    annual_ef_j: float,
    earth_area_m2: float,
    cfg: ImpactParameters,
) -> float:
    """
    Converts annual contrail energy forcing [J/yr] to tCO2_eq using Earth surface
    area derived from cs_area:
      RF [W/m^2]  = EF_annual / (A_Earth * seconds_per_year)
      ERF [W/m^2] = efficacy * RF
      tCO2_eq     = (ERF / AGWP100_CO2) / 1000
    """
    rf_w_m2 = annual_ef_j / (earth_area_m2 * SECONDS_PER_YEAR)
    erf_w_m2 = cfg.contrail_efficacy * rf_w_m2
    return (erf_w_m2 / cfg.agwp100_co2_w_m2_yr_per_kg) / 1000.0


def evaluate_set4_basic(
    data_dir: Path,
    annual_co2_kg: float,
    annual_nox_kg: float,
    mean_ef_per_km_j: float,
    one_way_distance_km: float,
    annual_flights: float,
    airline: str = "EUR",
    seats_per_flight: float | None = None,
    annual_fuel_kg: float | None = None,
    cfg: ImpactParameters | None = None,
) -> dict[str, Any]:
    """
    Runs the full data-driven Set 4 Basic impact & monetisation pipeline using
    Population_2015_c48.nc, GC_Output surface maps & cs_area and Set 1/3 results.
    """
    cfg = cfg or ImpactParameters()

    # 1. Load gridded population & GC_Output surface perturbations + Earth area
    pop_30plus_grid, total_pop, total_pop_30plus = load_population_30plus_grid(
        data_dir=data_dir,
        cfg=cfg,
    )
    delta_o3_ppbv_grid, delta_pm25_ugm3_grid, earth_area_m2 = load_gc_surface_and_area(
        data_dir=data_dir,
        annual_nox_kg=annual_nox_kg,
        airline=airline,
    )

    # 2. Gridded air-quality mortalities
    morts_o3 = o3_to_morts_gridded(delta_o3_ppbv_grid, pop_30plus_grid, cfg)
    morts_pm25 = pm25_to_morts_gridded(delta_pm25_ugm3_grid, pop_30plus_grid, cfg)
    morts_total = morts_o3 + morts_pm25

    # 3. Climate impacts [tCO2_eq / yr]
    climate_co2_tco2eq = annual_co2_kg / 1000.0
    climate_nox_tco2eq = nox_to_tco2eq(annual_nox_kg, cfg)
    climate_nox_and_co2_tco2eq = climate_co2_tco2eq + climate_nox_tco2eq

    annual_distance_km = one_way_distance_km * annual_flights
    annual_contrail_ef_j = mean_ef_per_km_j * annual_distance_km
    climate_contrail_tco2eq = contrail_ef_to_tco2eq(
        annual_ef_j=annual_contrail_ef_j,
        earth_area_m2=earth_area_m2,
        cfg=cfg,
    )
    climate_total_tco2eq = climate_nox_and_co2_tco2eq + climate_contrail_tco2eq

    # 4. Monetary valuation
    vsl_val = calc_us_vsl(cfg) * cfg.fx_rate_from_usd
    scc_val = cfg.scc_usd_per_tco2 * cfg.fx_rate_from_usd

    cost_aq_o3 = morts_o3 * vsl_val
    cost_aq_pm25 = morts_pm25 * vsl_val
    cost_aq_total = cost_aq_o3 + cost_aq_pm25

    cost_climate_co2 = climate_co2_tco2eq * scc_val
    cost_climate_nox = climate_nox_tco2eq * scc_val
    cost_climate_contrail = climate_contrail_tco2eq * scc_val
    cost_climate_total = cost_climate_co2 + cost_climate_nox + cost_climate_contrail

    cost_total = cost_climate_total + cost_aq_total
    climate_share_pct = (cost_climate_total / cost_total * 100.0) if cost_total != 0.0 else 0.0

    results: dict[str, Any] = {
        "currency": cfg.currency,
        "global_pop_total_from_nc": total_pop,
        "global_pop_30plus_from_nc": total_pop_30plus,
        "earth_area_m2_from_cs": earth_area_m2,
        "vsl_per_mortality": vsl_val,
        "scc_per_tco2eq": scc_val,
        # Mortalities
        "mortalities_o3": morts_o3,
        "mortalities_pm25": morts_pm25,
        "mortalities_total": morts_total,
        # Climate impacts [tCO2_eq]
        "climate_co2_tco2eq": climate_co2_tco2eq,
        "climate_nox_tco2eq": climate_nox_tco2eq,
        "climate_nox_and_co2_tco2eq": climate_nox_and_co2_tco2eq,
        "annual_contrail_ef_j": annual_contrail_ef_j,
        "climate_contrail_tco2eq": climate_contrail_tco2eq,
        "climate_total_tco2eq": climate_total_tco2eq,
        # Monetised impacts
        "cost_climate_co2": cost_climate_co2,
        "cost_climate_nox": cost_climate_nox,
        "cost_climate_contrail": cost_climate_contrail,
        "cost_climate_total": cost_climate_total,
        "cost_aq_o3": cost_aq_o3,
        "cost_aq_pm25": cost_aq_pm25,
        "cost_aq_total": cost_aq_total,
        "cost_total": cost_total,
        "climate_cost_share_pct": climate_share_pct,
    }

    if seats_per_flight is not None and seats_per_flight > 0.0:
        annual_ask = annual_distance_km * seats_per_flight
        results["annual_ask"] = annual_ask
        results["cost_per_ask"] = cost_total / annual_ask


    if annual_fuel_kg is not None:
        fuel_tonnes = float(annual_fuel_kg) / 1000.0
        fuel_price_per_t = (
            cfg.jet_fuel_price_usd_per_tonne
            * cfg.fuel_cost_multiplier
            * cfg.fx_rate_from_usd
        )
        annual_fuel_cost = fuel_tonnes * fuel_price_per_t
        results["annual_fuel_tonnes"] = fuel_tonnes
        results["fuel_price_per_tonne"] = fuel_price_per_t
        results["annual_fuel_cost"] = annual_fuel_cost
        results["total_social_and_fuel_cost"] = cost_total + annual_fuel_cost

    return results


def compare_bau_vs_saf(
    bau_set4: dict[str, Any],
    saf_set4: dict[str, Any],
) -> dict[str, float]:
    """
    Computes environmental cost-benefit metrics comparing BAU and SAF:
    - Avoided environmental cost (climate + AQ)
    - Incremental SAF fuel cost penalty
    - Net societal benefit (avoided env cost - fuel cost penalty)
    - Benefit-Cost Ratio (BCR)
    - Implied abatement cost [currency / tCO2_eq avoided]
    """
    bau_env = float(bau_set4["cost_total"])
    saf_env = float(saf_set4["cost_total"])
    env_benefit = bau_env - saf_env

    bau_fuel_cost = float(bau_set4.get("annual_fuel_cost", 0.0))
    saf_fuel_cost = float(saf_set4.get("annual_fuel_cost", 0.0))
    fuel_cost_penalty = saf_fuel_cost - bau_fuel_cost

    net_benefit = env_benefit - fuel_cost_penalty
    bcr = (env_benefit / fuel_cost_penalty) if fuel_cost_penalty > 0.0 else 0.0

    bau_tco2eq = float(bau_set4["climate_total_tco2eq"])
    saf_tco2eq = float(saf_set4["climate_total_tco2eq"])
    avoided_tco2eq = bau_tco2eq - saf_tco2eq
    abatement_cost_per_tco2eq = (
        fuel_cost_penalty / avoided_tco2eq if avoided_tco2eq > 0.0 else 0.0
    )

    env_reduction_pct = (env_benefit / bau_env * 100.0) if bau_env > 0.0 else 0.0
    climate_reduction_pct = (
        (avoided_tco2eq / bau_tco2eq * 100.0) if bau_tco2eq > 0.0 else 0.0
    )

    return {
        "bau_env_cost": bau_env,
        "saf_env_cost": saf_env,
        "avoided_env_cost": env_benefit,
        "env_cost_reduction_pct": env_reduction_pct,
        "bau_climate_tco2eq": bau_tco2eq,
        "saf_climate_tco2eq": saf_tco2eq,
        "avoided_climate_tco2eq": avoided_tco2eq,
        "climate_reduction_pct": climate_reduction_pct,
        "bau_fuel_cost": bau_fuel_cost,
        "saf_fuel_cost": saf_fuel_cost,
        "fuel_cost_penalty": fuel_cost_penalty,
        "net_societal_benefit": net_benefit,
        "benefit_cost_ratio": bcr,
        "abatement_cost_per_tco2eq": abatement_cost_per_tco2eq,
    }
