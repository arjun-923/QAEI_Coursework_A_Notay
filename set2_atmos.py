"""
Set 2 Basic: Atmospheric chemistry & air quality impacts (Tutorial 2 methodology).
Computes scaled changes in:
  - Total global ozone burden (kg and Gg)
  - Global area-weighted mean column ozone (DU and mDU)
  - Population-weighted surface ozone exposure (ppbv and pptv)
  - Population-weighted surface PM2.5 exposure (ug/m^3 and ng/m^3)
And plots global cubed-sphere maps (Ozone.png, PM.png) using c48_grid.nc4.
"""

from __future__ import annotations

from pathlib import Path
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

# Constants
SIMULATED_NOX_KG = 28.1e6          # 28.1 Gg NOx/yr simulated in GEOS-Chem
MOLAR_MASS_O3_KG = 48.0e-3         # kg/mol
MOLAR_MASS_AIR_KG = 28.97e-3       # kg/mol
DU_CONVERSION = 4.4615e-4          # mol/m^2 per Dobson Unit (DU)


def _find_file(data_dir: Path, *candidates: str, subdir: str = "GC_Output") -> Path:
    """Locate a data file inside data_dir/<subdir> as specified by the brief."""
    target_dir = data_dir / subdir
    for name in candidates:
        path = target_dir / name
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find any of {candidates} in {target_dir}. "
        f"Ensure path/to/data points to the folder containing '{subdir}'."
    )


def load_population(data_dir: Path) -> np.ndarray:
    """Load gridded headcount population ('pop') from Population_2015_c48.nc."""
    pop_path = _find_file(data_dir, "Population_2015_c48.nc")
    with xr.open_dataset(pop_path) as ds:
        if "pop" in ds.data_vars:
            pop = ds["pop"].values
        else:
            var_name = list(ds.data_vars)[0]
            pop = ds[var_name].values
    return np.squeeze(pop)


def calc_burden(global_o3_kg: np.ndarray) -> float:
    """Returns total global ozone mass [kg] from 3D ozone mass array [kg]."""
    return float(np.nansum(global_o3_kg))


def calc_column(global_o3_kg: np.ndarray, cs_area: np.ndarray) -> np.ndarray:
    """Converts 3D ozone mass [kg] and grid cell area [m^2] into 2D column ozone [DU]."""
    o3_mol = global_o3_kg / MOLAR_MASS_O3_KG
    o3_mol_per_m2 = np.nansum(o3_mol, axis=0) / cs_area
    return o3_mol_per_m2 / DU_CONVERSION


def calc_exposure(concentration: np.ndarray, population: np.ndarray) -> float:
    """Calculates population-weighted mean exposure: sum(P * delta_chi) / sum(P)."""
    valid = np.isfinite(concentration) & np.isfinite(population)
    return float(np.sum(population[valid] * concentration[valid]) / np.sum(population[valid]))


def evaluate_set2_basic(
    data_dir: Path,
    annual_nox_kg: float,
    airline: str = "EUR",
) -> dict[str, object]:
    """
    Run Set 2 Basic atmospheric impact calculations for the chosen airline
    using linear scaling against the 28.1 Gg NOx/yr GEOS-Chem simulation.
    """
    scale_factor = annual_nox_kg / SIMULATED_NOX_KG
    airline_lower = airline.lower()

    base_path = _find_file(
        data_dir,
        "base_data_v2.npz",
        "baseline.npz",
        "BASELINE.npz",
    )
    case_path = _find_file(
        data_dir,
        f"{airline_lower}_data_v2.npz",
        f"{airline}_data_v2.npz",
        f"{airline}.npz",
        f"{airline_lower}.npz",
    )
    population = load_population(data_dir)

    with np.load(base_path) as base, np.load(case_path) as case:
        cs_area = case["cs_area"]

        # 1. Total global ozone burden change
        delta_global_o3_kg = (case["mean_global_O3"] - base["mean_global_O3"]) * scale_factor
        delta_o3_burden_kg = calc_burden(delta_global_o3_kg)
        delta_o3_burden_gg = delta_o3_burden_kg / 1e6
        delta_o3_burden_tg = delta_o3_burden_kg / 1e9

        # 2. Column ozone change (global area-weighted mean)
        delta_o3_col_du_map = calc_column(delta_global_o3_kg, cs_area)
        mean_delta_o3_col_du = float(
            np.nansum(delta_o3_col_du_map * cs_area) / np.nansum(cs_area)
        )
        mean_delta_o3_col_mdu = mean_delta_o3_col_du * 1e3

        # 3. Surface ozone exposure change (mol/mol -> ppbv and pptv)
        delta_sfc_o3_mol = (case["mean_sfc_O3"] - base["mean_sfc_O3"]) * scale_factor
        delta_sfc_o3_ppbv_map = np.squeeze(delta_sfc_o3_mol * 1e9)
        delta_sfc_o3_pptv_map = delta_sfc_o3_ppbv_map * 1e3
        o3_exposure_ppbv = calc_exposure(delta_sfc_o3_ppbv_map, population)
        o3_exposure_pptv = o3_exposure_ppbv * 1e3

        # 4. Surface PM2.5 exposure change (ug/m^3 -> ug/m^3 and ng/m^3)
        delta_sfc_pm_ugm3_map = np.squeeze(
            (case["mean_sfc_PM"] - base["mean_sfc_PM"]) * scale_factor
        )
        delta_sfc_pm_ngm3_map = delta_sfc_pm_ugm3_map * 1e3
        pm_exposure_ugm3 = calc_exposure(delta_sfc_pm_ugm3_map, population)
        pm_exposure_ngm3 = pm_exposure_ugm3 * 1e3

    return {
        "nox_scale_factor": scale_factor,
        "delta_o3_burden_tg": delta_o3_burden_tg,
        "delta_o3_burden_gg": delta_o3_burden_gg,
        "delta_o3_burden_kg": delta_o3_burden_kg,
        "delta_o3_column_du": mean_delta_o3_col_du,
        "delta_o3_column_mdu": mean_delta_o3_col_mdu,
        "delta_sfc_o3_exposure_ppbv": o3_exposure_ppbv,
        "delta_sfc_o3_exposure_pptv": o3_exposure_pptv,
        "delta_sfc_pm25_exposure_ugm3": pm_exposure_ugm3,
        "delta_sfc_pm25_exposure_ngm3": pm_exposure_ngm3,
        # 2D cubed-sphere [6, 48, 48] maps for plotting
        "delta_sfc_o3_pptv_map": delta_sfc_o3_pptv_map,
        "delta_sfc_pm25_ngm3_map": delta_sfc_pm_ngm3_map,
    }


def plot_sfc_cs(
    grid_data: xr.Dataset,
    plot_data: np.ndarray,
    label: str = "Data",
    title: str | None = None,
):
    """
    Plot a [6, N, N] cubed-sphere surface field on a global PlateCarree map
    (based on Appendix C of the QAEI coursework specification).
    """
    cs_lons = grid_data["lon"].values
    cs_lats = grid_data["lat"].values

    f, ax = plt.subplots(
        1, 1, figsize=(10, 5.5), subplot_kw={"projection": ccrs.PlateCarree()}
    )
    im_vec = []
    clim = [np.inf, -np.inf]

    for i_f in range(6):
        im = ax.pcolormesh(cs_lons[i_f, ...], cs_lats[i_f, ...], plot_data[i_f, ...])
        im_vec.append(im)
        im_clim = im.get_clim()
        clim[0] = min(clim[0], im_clim[0])
        clim[1] = max(clim[1], im_clim[1])

    max_abs = float(np.max(np.abs(clim)))
    sym_clim = np.array([-1.0, 1.0]) * (max_abs if max_abs > 0 else 1.0)

    for im in im_vec:
        im.set_cmap("RdBu_r")
        im.set_clim(sym_clim)

    cb = plt.colorbar(im_vec[-1], ax=ax, orientation="horizontal", pad=0.06, aspect=40)
    cb.set_label(label)
    ax.coastlines()
    ax.set_global()
    if title:
        ax.set_title(title)

    return f, ax, im_vec, cb


def plot_set2_maps(
    set2_results: dict[str, object],
    data_dir: Path,
    output_dir: Path,
    case_label: str = "Set 2 Basic",
) -> None:
    """Save Ozone.png (pptv) and PM.png (ng/m^3) to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    grid_path = _find_file(data_dir, "c48_grid.nc4", "c48_grid.nc")

    with xr.open_dataset(grid_path) as grid_data:
        # 1. Surface Ozone map -> Ozone.png
        f_o3, _, _, _ = plot_sfc_cs(
            grid_data=grid_data,
            plot_data=np.asarray(set2_results["delta_sfc_o3_pptv_map"]),
            label="Surface O3 mixing ratio change [pptv]",
            title=f"{case_label} - Surface Ozone Change (Budget 737 MAX 8, STN -> BER)",
        )
        o3_path = output_dir / "Ozone.png"
        f_o3.savefig(o3_path, dpi=300, bbox_inches="tight")
        plt.close(f_o3)

        # 2. Surface PM2.5 map -> PM.png
        f_pm, _, _, _ = plot_sfc_cs(
            grid_data=grid_data,
            plot_data=np.asarray(set2_results["delta_sfc_pm25_ngm3_map"]),
            label="Surface PM2.5 concentration change [ng m$^{-3}$]",
            title=f"{case_label} - Surface PM2.5 Change (Budget 737 MAX 8, STN -> BER)",
        )
        pm_path = output_dir / "PM.png"
        f_pm.savefig(pm_path, dpi=300, bbox_inches="tight")
        plt.close(f_pm)

    print(f"Wrote {o3_path} and {pm_path}")