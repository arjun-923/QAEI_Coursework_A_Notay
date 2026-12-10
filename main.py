"""
Entry point for QAEI coursework evaluation (Sets 1-4 Basic & Advanced).

Budget airline case: Boeing 737 MAX 8 (B38M), 2x CFM International LEAP-1B,
STN -> BER, 99% load factor.

Usage:
    python3 main.py path/to/data
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

from set1 import (
    MissionParameters,
    MonteCarloConfig,
    PycontrailsMEEMConfig,
    evaluate_meem_along_trajectory,
    evaluate_set1_basic,
    evaluate_set1_pycontrails,
    plot_global_fuelburn_map,
    plot_pycontrails_flight_diagnostics,
    run_monte_carlo_comparison,
    write_monte_carlo_comparison_report,
    write_monte_carlo_dat,
)
from set2_atmos import evaluate_set2_basic, plot_set2_maps
from set3_contrails import evaluate_set3_contrails_basic
from set4_impact import ImpactParameters, compare_bau_vs_saf, evaluate_set4_basic


def write_numerical_dat(
    output_path: Path,
    results: dict[str, object],
    header: str,
    labelled_keys: list[tuple[str, str]],
    mode: str = "w",
) -> None:
    """Writes or appends selected numerical metrics to numerical.dat with labels and units."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open(mode, encoding="utf-8") as f:
        if mode == "a":
            f.write("\n")
        f.write(f"{header}\n")
        for key, label in labelled_keys:
            if key in results and results[key] is not None:
                val = results[key]
                if isinstance(val, float):
                    f.write(f"{label}: {val:.6e}\n")
                else:
                    f.write(f"{label}: {val}\n")


def _resolve_contrails_dir(data_dir: Path) -> Path:
    """Finds QAEI_Contrails either inside data_dir or alongside main.py."""
    candidates = [
        data_dir / "QAEI_Contrails",
        Path(__file__).resolve().parent / "QAEI_Contrails",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not find 'QAEI_Contrails' folder in "
        f"'{candidates[0]}' or '{candidates[1]}'."
    )


@dataclass
class SAFConfig:
    """SAF scenario scaling factors relative to conventional Jet-A1 (BAU)."""
    co2_scale_factor: float = 1.0           # No lifecycle CO2 reduction
    sox_scale_factor: float = 0.0           # Sulphur-free
    nox_scale_factor: float = 0.95          # 5% less NOx
    nvpm_scale_factor: float = 0.50         # 50% fewer particles
    contrail_ef_scale_factor: float = 0.70  # ~30% contrail EF reduction for 50% nvPM cut
    fuel_cost_multiplier: float = 2.0       # 2x conventional jet fuel cost


def write_bau_vs_saf_report(
    output_path: Path,
    basic_comp: dict[str, float],
    adv_comp: dict[str, float],
    ccy: str,
    saf_cfg: SAFConfig,
) -> None:
    """Writes and prints a side-by-side BAU vs. SAF cost-benefit comparison table."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# QAEI Coursework - BAU vs. SAF Environmental Cost-Benefit Comparison (Budget 737 MAX 8, STN -> BER)",
        f"# Assumptions: CO2x{saf_cfg.co2_scale_factor}, NOxx{saf_cfg.nox_scale_factor}, "
        f"nvPMx{saf_cfg.nvpm_scale_factor}, SOxx{saf_cfg.sox_scale_factor}, "
        f"ContrailEFx{saf_cfg.contrail_ef_scale_factor}, FuelCostx{saf_cfg.fuel_cost_multiplier}",
        "",
        f"{'Metric':<48} | {'Basic':>18} | {'Advanced':>18}",
        "-" * 90,
    ]

    rows = [
        ("BAU Total Climate Impact [tCO2eq/yr]", "bau_climate_tco2eq", ",.1f"),
        ("SAF Total Climate Impact [tCO2eq/yr]", "saf_climate_tco2eq", ",.1f"),
        ("Avoided Climate Impact [tCO2eq/yr]", "avoided_climate_tco2eq", ",.1f"),
        ("Climate Impact Reduction [%]", "climate_reduction_pct", ".2f"),
        (f"BAU Environmental Cost [{ccy}/yr]", "bau_env_cost", ",.2f"),
        (f"SAF Environmental Cost [{ccy}/yr]", "saf_env_cost", ",.2f"),
        (f"Avoided Environmental Cost (Benefit) [{ccy}/yr]", "avoided_env_cost", ",.2f"),
        ("Environmental Cost Reduction [%]", "env_cost_reduction_pct", ".2f"),
        (f"BAU Annual Fuel Cost [{ccy}/yr]", "bau_fuel_cost", ",.2f"),
        (f"SAF Annual Fuel Cost [{ccy}/yr]", "saf_fuel_cost", ",.2f"),
        (f"Incremental SAF Fuel Cost (Penalty) [{ccy}/yr]", "fuel_cost_penalty", ",.2f"),
        (f"Net Societal Benefit (Benefit - Penalty) [{ccy}/yr]", "net_societal_benefit", "+,.2f"),
        ("Benefit-Cost Ratio (BCR) [-]", "benefit_cost_ratio", ".3f"),
        (f"Implied Abatement Cost [{ccy}/tCO2eq]", "abatement_cost_per_tco2eq", ",.2f"),
    ]

    for label, key, fmt in rows:
        b_val = format(basic_comp[key], fmt)
        a_val = format(adv_comp[key], fmt)
        lines.append(f"{label:<48} | {b_val:>18} | {a_val:>18}")

    report_text = "\n".join(lines) + "\n"
    output_path.write_text(report_text, encoding="utf-8")
    print("\n" + report_text)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run QAEI Set 1-4 evaluations (Basic and Advanced) "
            "for the Budget 737 MAX 8 case."
        )
    )
    parser.add_argument(
        "data_dir",
        type=Path,
        help="Path to coursework data directory containing Emissions and GC_Output.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating diagnostic plots and maps.",
    )
    parser.add_argument(
        "--run-mc",
        action="store_true",
        help="Run matched Set 1 Basic vs. Advanced Monte Carlo uncertainty analysis.",
    )
    parser.add_argument(
        "--mc-samples",
        type=int,
        default=200,
        help="Number of Monte Carlo samples when --run-mc is enabled (default: 200).",
    )
    args = parser.parse_args()

    params = MissionParameters()
    impact_cfg = ImpactParameters()
    ccy = impact_cfg.currency

    annual_flights = 2.0 * params.round_trips_per_day * params.days_per_year
    seats_per_flight = getattr(params, "seats", None) or getattr(params, "seat_capacity", None)

    # ---------------------------------------------------------
    # Brief-aligned output key mappings for numerical.dat
    # ---------------------------------------------------------
    basic_set1_keys = [
        ("annual_fuel_kg", "Total annual cruise fuel burn [kg fuel/yr]"),
        ("annual_co2_kg", "Total annual cruise CO2 emissions [kg CO2/yr]"),
        ("annual_nox_kg", "Total annual cruise NOx emissions [kg NOx/yr]"),
        ("annual_nvpm_number", "Total annual cruise nvPM particle number [#/yr]"),
        ("annual_nvpm_mass_kg", "Total annual cruise nvPM mass [kg nvPM/yr]")
    ]

    adv_set1_keys = [
        ("cruise_annual_fuel_kg", "Total annual cruise fuel burn [kg fuel/yr]"),
        ("cruise_annual_co2_kg", "Total annual cruise CO2 emissions [kg CO2/yr]"),
        ("cruise_annual_nox_kg", "Total annual cruise NOx emissions [kg NOx/yr]"),
        ("cruise_annual_nvpm_number", "Total annual cruise nvPM particle number [#/yr]"),
        ("cruise_annual_nvpm_mass_kg", "Total annual cruise nvPM mass [kg nvPM/yr]")
    ]

    set2_keys = [
        ("delta_o3_burden_tg", "Total change in global ozone [Tg]"),
    ]

    set3_keys = [
        ("frac_cooling_pct", "Fraction of annual flights producing net cooling contrail [%]"),
        ("frac_warming_pct", "Fraction of annual flights producing net warming contrail [%]"),
    ]

    set4_keys = [
        ("mortalities_o3", "Worldwide surface ozone mortalities [deaths/yr]"),
        ("mortalities_pm25", "Worldwide surface PM2.5 mortalities [deaths/yr]"),
        ("mortalities_total", "Total worldwide ozone and PM2.5 mortalities [deaths/yr]"),
        ("climate_co2_tco2eq", "Climate impact due to CO2 [tCO2 eq/yr]"),
        ("climate_nox_tco2eq", "Climate impact due to NOx [tCO2 eq/yr]"),
        ("climate_nox_and_co2_tco2eq", "Climate impact due to NOx and CO2 [tCO2 eq/yr]"),
        ("climate_contrail_tco2eq", "Climate impact due to contrails [tCO2 eq/yr]"),
        ("cost_climate_co2", f"Monetary environmental impact - Climate CO2 [{ccy}/yr]"),
        ("cost_climate_nox", f"Monetary environmental impact - Climate NOx [{ccy}/yr]"),
        ("cost_climate_contrail", f"Monetary environmental impact - Climate contrails [{ccy}/yr]"),
        ("cost_aq_o3", f"Monetary environmental impact - Air quality ozone [{ccy}/yr]"),
        ("cost_aq_pm25", f"Monetary environmental impact - Air quality PM2.5 [{ccy}/yr]"),
        ("cost_total", f"Total monetary value of environmental impacts [{ccy}/yr]"),
    ]

    # ---------------------------------------------------------
    # 1. Set 1 Basic evaluation -> Results_Basic/numerical.dat
    # ---------------------------------------------------------
    print("Running Set 1 Basic evaluation (Budget 737 MAX 8, STN -> BER)...")
    basic_out = evaluate_set1_basic(params)

    basic_file = Path("Results_Basic") / "numerical.dat"
    write_numerical_dat(
        basic_file,
        basic_out,
        "# QAEI Coursework - Set 1 Basic (Annual Cruise Emissions)",
        basic_set1_keys,
        mode="w",
    )

    # ---------------------------------------------------------
    # 2. Set 2 Basic evaluation -> append to Results_Basic/numerical.dat
    # ---------------------------------------------------------
    print("Running Set 2 Basic atmospheric & air quality evaluation (EUR)...")
    set2_basic_out = evaluate_set2_basic(
        data_dir=args.data_dir,
        annual_nox_kg=float(basic_out["annual_nox_kg"]),
        airline="EUR",
    )

    write_numerical_dat(
        basic_file,
        set2_basic_out,
        "# QAEI Coursework - Set 2 Basic (Global Ozone Change)",
        set2_keys,
        mode="a",
    )

    # ---------------------------------------------------------
    # 3. Set 3 Basic contrails evaluation -> append to Results_Basic/numerical.dat
    # ---------------------------------------------------------
    print("Running Set 3 Basic contrails evaluation (EUR)...")
    contrails_dir = _resolve_contrails_dir(args.data_dir)
    set3_basic_out = evaluate_set3_contrails_basic(
        contrails_dir=contrails_dir,
        airline_key="EUR",
    )

    write_numerical_dat(
        basic_file,
        set3_basic_out,
        "# QAEI Coursework - Set 3 Basic (Contrail Occurrence Fractions)",
        set3_keys,
        mode="a",
    )

    # ---------------------------------------------------------
    # 4. Set 4 Basic impact & valuation -> append to Results_Basic/numerical.dat
    # ---------------------------------------------------------
    print("Running Set 4 Basic impact & valuation evaluation (EUR)...")
    basic_dist_km = float(basic_out.get("distance_km", set3_basic_out["route_distance_km"]))
    set4_basic_out = evaluate_set4_basic(
        data_dir=args.data_dir,
        annual_co2_kg=float(basic_out["annual_co2_kg"]),
        annual_nox_kg=float(basic_out["annual_nox_kg"]),
        mean_ef_per_km_j=float(set3_basic_out["mean_ef_per_km_j"]),
        one_way_distance_km=basic_dist_km,
        annual_flights=annual_flights,
        airline="EUR",
        seats_per_flight=seats_per_flight,
        cfg=impact_cfg,
        annual_fuel_kg=float(basic_out["annual_fuel_kg"]),
    )

    write_numerical_dat(
        basic_file,
        set4_basic_out,
        f"# QAEI Coursework - Set 4 Basic (Mortalities, Climate & Valuation [{ccy}])",
        set4_keys,
        mode="a",
    )
    print(f"Wrote {basic_file}")

    # ---------------------------------------------------------
    # 5. Set 1-4 Advanced evaluation -> Results_Advanced/numerical.dat
    # ---------------------------------------------------------
    print("Running pycontrails Poll-Schumann trajectory and NOx evaluation...")
    adv_out = evaluate_set1_pycontrails(params=params)

    print("Running pycontrails MEEM 2 nvPM mass and number evaluation...")
    meem_cfg = PycontrailsMEEMConfig.from_mission_params(params)
    meem_out = evaluate_meem_along_trajectory(
        adv_out=adv_out,
        params=params,
        cfg=meem_cfg,
        debug=False,
    )
    adv_out.update(meem_out)

    adv_file = Path("Results_Advanced") / "numerical.dat"
    write_numerical_dat(
        adv_file,
        adv_out,
        "# QAEI Coursework - Set 1 Advanced (Annual Cruise Emissions)",
        adv_set1_keys,
        mode="w",
    )

    print("Running Set 2 atmospheric & air quality evaluation with Advanced NOx (EUR)...")
    set2_adv_out = evaluate_set2_basic(
        data_dir=args.data_dir,
        annual_nox_kg=float(adv_out["cruise_annual_nox_kg"]),
        airline="EUR",
    )
    write_numerical_dat(
        adv_file,
        set2_adv_out,
        "# QAEI Coursework - Set 2 Advanced (Global Ozone Change)",
        set2_keys,
        mode="a",
    )

    write_numerical_dat(
        adv_file,
        set3_basic_out,
        "# QAEI Coursework - Set 3 Advanced (Contrail Occurrence Fractions)",
        set3_keys,
        mode="a",
    )

    print("Running Set 4 impact & valuation with Advanced emissions (EUR)...")
    set4_adv_out = evaluate_set4_basic(
        data_dir=args.data_dir,
        annual_co2_kg=float(adv_out["cruise_annual_co2_kg"]),
        annual_nox_kg=float(adv_out["cruise_annual_nox_kg"]),
        mean_ef_per_km_j=float(set3_basic_out["mean_ef_per_km_j"]),
        one_way_distance_km=float(adv_out["distance_km"]),
        annual_flights=annual_flights,
        airline="EUR",
        seats_per_flight=seats_per_flight,
        cfg=impact_cfg,
        annual_fuel_kg=float(adv_out["cruise_annual_fuel_kg"]),
    )
    write_numerical_dat(
        adv_file,
        set4_adv_out,
        f"# QAEI Coursework - Set 4 Advanced (Mortalities, Climate & Valuation [{ccy}])",
        set4_keys,
        mode="a",
    )
    print(f"Wrote {adv_file}")

    # ---------------------------------------------------------
    # 5b. SAF Scenario Evaluation (Basic & Advanced) -> Results_SAF/
    # ---------------------------------------------------------
    print("Running SAF scenario evaluation (Basic & Advanced)...")
    saf_cfg = SAFConfig()
    saf_impact_cfg = replace(impact_cfg, fuel_cost_multiplier=saf_cfg.fuel_cost_multiplier)

    set3_saf_out = evaluate_set3_contrails_basic(
        contrails_dir=contrails_dir,
        airline_key="EUR",
        ef_scale_factor=saf_cfg.contrail_ef_scale_factor,
    )

    set4_basic_saf = evaluate_set4_basic(
        data_dir=args.data_dir,
        annual_co2_kg=float(basic_out["annual_co2_kg"]) * saf_cfg.co2_scale_factor,
        annual_nox_kg=float(basic_out["annual_nox_kg"]) * saf_cfg.nox_scale_factor,
        mean_ef_per_km_j=float(set3_saf_out["mean_ef_per_km_j"]),
        one_way_distance_km=basic_dist_km,
        annual_flights=annual_flights,
        airline="EUR",
        seats_per_flight=seats_per_flight,
        annual_fuel_kg=float(basic_out["annual_fuel_kg"]),
        cfg=saf_impact_cfg,
    )

    set4_adv_saf = evaluate_set4_basic(
        data_dir=args.data_dir,
        annual_co2_kg=float(adv_out["cruise_annual_co2_kg"]) * saf_cfg.co2_scale_factor,
        annual_nox_kg=float(adv_out["cruise_annual_nox_kg"]) * saf_cfg.nox_scale_factor,
        mean_ef_per_km_j=float(set3_saf_out["mean_ef_per_km_j"]),
        one_way_distance_km=float(adv_out["distance_km"]),
        annual_flights=annual_flights,
        airline="EUR",
        seats_per_flight=seats_per_flight,
        annual_fuel_kg=float(adv_out["cruise_annual_fuel_kg"]),
        cfg=saf_impact_cfg,
    )

    basic_bau_vs_saf = compare_bau_vs_saf(set4_basic_out, set4_basic_saf)
    adv_bau_vs_saf = compare_bau_vs_saf(set4_adv_out, set4_adv_saf)

    saf_keys = set4_keys + [
        ("climate_total_tco2eq", "Total annual climate impact (CO2 + NOx + Contrails) [tCO2 eq/yr]"),
        ("cost_climate_total", f"Total monetary climate impact [{ccy}/yr]"),
        ("cost_aq_total", f"Total monetary air quality impact [{ccy}/yr]"),
        ("annual_fuel_cost", f"Annual SAF fuel cost [{ccy}/yr]"),
    ]

    saf_dir = Path("Results_SAF")
    write_numerical_dat(
        saf_dir / "basic_saf.dat",
        set4_basic_saf,
        f"# QAEI Coursework - Set 4 Basic SAF [{ccy}]",
        saf_keys,
        mode="w",
    )
    write_numerical_dat(
        saf_dir / "advanced_saf.dat",
        set4_adv_saf,
        f"# QAEI Coursework - Set 4 Advanced SAF [{ccy}]",
        saf_keys,
        mode="w",
    )
    write_bau_vs_saf_report(
        output_path=saf_dir / "bau_vs_saf_comparison.txt",
        basic_comp=basic_bau_vs_saf,
        adv_comp=adv_bau_vs_saf,
        ccy=ccy,
        saf_cfg=saf_cfg,
    )

    # ---------------------------------------------------------
    # 6. Monte Carlo Uncertainty Comparison
    # ---------------------------------------------------------
    if args.run_mc:
        print(f"Running Set 1 Monte Carlo comparison (N={args.mc_samples})...")
        mc_cfg = MonteCarloConfig(n_samples=args.mc_samples)
        mc_out = run_monte_carlo_comparison(
            params=params,
            base_meem_cfg=meem_cfg,
            mc_cfg=mc_cfg,
        )
        mc_dat = Path("Results_Advanced") / "monte_carlo.dat"
        mc_txt = Path("Results_Advanced") / "monte_carlo_report.txt"
        write_monte_carlo_dat(mc_dat, mc_out)
        write_monte_carlo_comparison_report(mc_txt, mc_out)
        print(f"Wrote {mc_dat} and {mc_txt}")

    # ---------------------------------------------------------
    # 7. Graphical outputs (Maps & Flight Diagnostics)
    # ---------------------------------------------------------
    if not args.no_plots:
        plot_global_fuelburn_map(
            results=basic_out,
            params=params,
            output_path=Path("Results_Basic") / "Fuelburn.png",
            title="Set 1 Basic - Total Annual Fuel Burned (Budget 737 MAX 8, STN -> BER)",
        )
        plot_global_fuelburn_map(
            results=adv_out,
            params=params,
            output_path=Path("Results_Advanced") / "Fuelburn.png",
            title="Set 1 Advanced - Total Annual Fuel Burned (pycontrails PS B38M, STN -> BER)",
        )
        plot_pycontrails_flight_diagnostics(
            adv_out=adv_out,
            output_dir=Path("Results_Advanced"),
        )

        plot_set2_maps(
            set2_results=set2_basic_out,
            data_dir=args.data_dir,
            output_dir=Path("Results_Basic"),
            case_label="Basic",
        )
        plot_set2_maps(
            set2_results=set2_adv_out,
            data_dir=args.data_dir,
            output_dir=Path("Results_Advanced"),
            case_label="Advanced",
        )

    print("All Set 1-4 budget evaluations completed successfully.")


if __name__ == "__main__":
    main()