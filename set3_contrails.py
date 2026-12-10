from pathlib import Path
import numpy as np


def evaluate_set3_contrails_basic(
    contrails_dir: Path,
    airline_key: str = "EUR",
    ef_scale_factor: float = 1.0,
) -> dict[str, float]:
    """
    Evaluates annual contrail statistics for a given airline (e.g. 'EUR')
    from the 12 monthly <airline_key>_MM.npz files in QAEI_Contrails.
    Optional ef_scale_factor scales energy forcing for SAF scenarios.
    """
    file_paths = sorted(contrails_dir.glob(f"{airline_key}_*.npz"))
    if not file_paths:
        raise FileNotFoundError(
            f"No '{airline_key}_*.npz' files found in '{contrails_dir}'."
        )

    all_ef = []
    distances_km = []

    for fp in file_paths:
        with np.load(fp, allow_pickle=True) as data:
            ef_month = np.asarray(data["ef"], dtype=float).ravel() * float(ef_scale_factor)
            dist_km = float(np.asarray(data["distance_in_km"]).item())

            all_ef.append(ef_month)
            distances_km.append(dist_km)

    ef_annual = np.concatenate(all_ef)
    ef_annual = ef_annual[~np.isnan(ef_annual)]

    total_flights = len(ef_annual)
    mean_distance_km = float(np.mean(distances_km))

    n_cooling = int(np.sum(ef_annual < 0.0))
    n_warming = int(np.sum(ef_annual > 0.0))
    n_zero = int(np.sum(ef_annual == 0.0))

    frac_cooling_pct = (n_cooling / total_flights) * 100.0
    frac_warming_pct = (n_warming / total_flights) * 100.0
    frac_zero_pct = (n_zero / total_flights) * 100.0

    mean_ef_per_flight_j = float(np.mean(ef_annual))
    mean_ef_per_km_j = mean_ef_per_flight_j / mean_distance_km

    return {
        "files_processed": len(file_paths),
        "total_simulated_flights": total_flights,
        "route_distance_km": mean_distance_km,
        "ef_scale_factor": float(ef_scale_factor),
        "n_cooling": n_cooling,
        "n_warming": n_warming,
        "n_zero": n_zero,
        "frac_cooling_pct": frac_cooling_pct,
        "frac_warming_pct": frac_warming_pct,
        "frac_zero_pct": frac_zero_pct,
        "mean_ef_per_flight_j": mean_ef_per_flight_j,
        "mean_ef_per_km_j": mean_ef_per_km_j,
    }


if __name__ == "__main__":
    contrails_dir = Path(__file__).resolve().parent / "QAEI_Contrails"
    res = evaluate_set3_contrails_basic(contrails_dir, airline_key="EUR")

    print(f"Files processed: {res['files_processed']} (EUR_01.npz - EUR_12.npz)")
    print(f"Total simulated daily flights: {res['total_simulated_flights']}")
    print(f"Route distance: {res['route_distance_km']:.2f} km\n")

    print("Fraction of annual flights producing (%):")
    print(f"  - Net cooling contrail: {res['frac_cooling_pct']:.2f}% ({res['n_cooling']}/{res['total_simulated_flights']})")
    print(f"  - Net warming contrail: {res['frac_warming_pct']:.2f}% ({res['n_warming']}/{res['total_simulated_flights']})")
    print(f"  - No persistent contrail: {res['frac_zero_pct']:.2f}% ({res['n_zero']}/{res['total_simulated_flights']})\n")

    print(f"Mean EF per flight: {res['mean_ef_per_flight_j']:.3e} J")
    print(f"Mean EF per km flown: {res['mean_ef_per_km_j']:.3e} J/km ({res['mean_ef_per_km_j'] * 1e-9:.3f} GJ/km)")