# Arjun Notay QAEI Coursework — Environmental Impact Assessment (Budget Airline Case)

Python codebase for the **Quantification of Aerospace Environmental Impacts (QAEI)** assessment, evaluating annual cruise emissions, atmospheric composition perturbations, contrail forcing, health and climate impacts, and Sustainable Aviation Fuel (SAF) cost-benefit trade-offs.

## Case Study Configuration

- **Airline Archetype:** Budget Carrier (`EUR` dataset key)
- **Aircraft:** Boeing 737 MAX 8 (`B38M`)
- **Engines:** 2 × CFM International LEAP-1B
- **Route:** London Stansted (`STN`) ↔ Berlin Brandenburg (`BER`), 1 round trip/day (730 flights/year)
- **Load Factor:** 99%
- **Selected Advanced Method (Set 1):** Full-flight trajectory performance and fuel burn via `pycontrails` Poll–Schumann (`PSFlight`), coupled with trajectory NOₓ (`pycontrails.models.emissions.Emissions`) and non-volatile particulate matter (`MEEM2`), plus matched Monte Carlo uncertainty quantification.

## Repository Structure

- `main.py` — Command-line entry point executing Sets 1–4 (Basic and Advanced), BAU vs. SAF scenario comparisons, optional Monte Carlo sampling, and Cartopy map generation.
- `set1.py` — Set 1 Basic (Breguet cruise fuel burn + BFFM2 NOₓ and nvPM), Set 1 Advanced (`pycontrails` Poll–Schumann + MEEM2), 1° × 1° global fuel burn mapping, and matched Monte Carlo uncertainty analysis.
- `set2_atmos.py` — Set 2 atmospheric chemistry and air quality module computing global tropospheric O₃ burden change and gridded surface ΔO₃ / ΔPM₂.₅ fields.
- `set3_contrails.py` — Set 3 contrail energy forcing module processing monthly `EUR_*.npz` simulation files to obtain net cooling and net warming contrail flight fractions.
- `set4_impact.py` — Set 4 impact and valuation module computing global O₃ and PM₂.₅ mortalities, GWP₁₀₀ climate impacts (tCO₂ eq), monetised environmental damages, and BAU vs. SAF cost-benefit metrics.

## Environment Setup

Create and activate the Conda environment with the required dependencies:

```bash
conda create --name qaei -c conda-forge python=3.12 numpy scipy xarray netCDF4 pandas matplotlib cartopy pycontrails tqdm
conda activate qaei
```

## Input Data Structure

The runner expects a `path/to/data` directory containing the QAEI coursework input subdirectories:

```text
path/to/data/
├── Emissions/
├── GC_Output/
│   ├── base_data_v2.npz
│   ├── eur_data_v2.npz
│   ├── c48_grid.nc4
│   └── Population_2015_c48.nc
└── QAEI_Contrails/
    └── EUR_01.npz ... EUR_12.npz
```

*(Note: Coursework input datasets are excluded from this repository and supplied at runtime via the CLI path argument.)*

## Usage

Run the full Basic and Advanced evaluation suite:

```bash
python3 main.py path/to/data
```

### Optional CLI Flags

- **Include matched Set 1 Monte Carlo uncertainty analysis (default 200 samples):**
  ```bash
  python3 main.py path/to/data --run-mc --mc-samples 200
  ```
- **Skip generating maps and diagnostic plots:**
  ```bash
  python3 main.py path/to/data --no-plots
  ```

## Outputs

Running `main.py` generates three output directories in the working directory:

- `Results_Basic/`
  - `numerical.dat` — Labelled numerical metrics for Sets 1–4 using basic methods.
  - `Fuelburn.png`, `Ozone.png`, `PM.png` — Global Cartopy maps of annual fuel burn (kg km⁻²), surface ΔO₃ (pptv), and surface ΔPM₂.₅ (ng m⁻³).
- `Results_Advanced/`
  - `numerical.dat` — Labelled numerical metrics using the Set 1 `pycontrails` Poll–Schumann + MEEM2 model coupled with Sets 2–4.
  - `Fuelburn.png`, `Ozone.png`, `PM.png` — Global Cartopy maps for the advanced case, alongside flight profile diagnostic plots.
  - `monte_carlo.dat` & `monte_carlo_report.txt` — Uncertainty distributions and variance contributions (generated when `--run-mc` is passed).
- `Results_SAF/`
  - `basic_saf.dat`, `advanced_saf.dat`, `bau_vs_saf_comparison.txt` — Environmental impact and net societal cost-benefit comparison between conventional Jet-A1 (BAU) and sulphur-free SAF (0% lifecycle CO₂ reduction in baseline sensitivity, −5% NOₓ, −50% nvPM, 2× fuel cost).
