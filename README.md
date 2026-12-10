# Arjun Notay QAEI Coursework — Environmental Impact Assessment (Budget Airline Case)

Python codebase for the **Quantification of Aerospace Environmental Impacts (QAEI)** assessment, evaluating annual cruise emissions, atmospheric composition perturbations, contrail forcing, health and climate impacts and Sustainable Aviation Fuel (SAF) cost-benefit trade-offs.

## Case Study Configuration

- **Airline Archetype:** Budget Carrier (`EUR` dataset key)
- **Aircraft:** Boeing 737 MAX 8 (`B38M`)
- **Engines:** 2 × CFM International LEAP-1B
- **Route:** London Stansted (`STN`) $\leftrightarrow$ Berlin Brandenburg (`BER`), 1 round trip/day (730 flights/year)
- **Load Factor:** 99%
- **Selected Advanced Method (Set 1):** Full-flight trajectory performance and fuel burn via `pycontrails` Poll–Schumann (`PSFlight`), coupled with trajectory $\text{NO}_x$ (`pycontrails.models.emissions.Emissions`) and non-volatile particulate matter (`MEEM2`), plus matched Monte Carlo uncertainty quantification.

## Repository Structure

- `main.py` — Command-line entry point executing Sets 1–4 (Basic and Advanced), BAU vs. SAF scenario comparisons, optional Monte Carlo sampling, and Cartopy map generation.
- `set1.py` — Set 1 Basic (Breguet cruise fuel burn + BFFM2 $\text{NO}_x$ and nvPM), Set 1 Advanced (`pycontrails` Poll–Schumann + MEEM2), $1^\circ \times 1^\circ$ global fuel burn mapping, and matched Monte Carlo uncertainty analysis.
- `set2_atmos.py` — Set 2 atmospheric chemistry and air quality module computing global tropospheric $\text{O}_3$ burden change and gridded surface $\Delta \text{O}_3$ / $\Delta \text{PM}_{2.5}$ fields.
- `set3_contrails.py` — Set 3 contrail energy forcing module processing monthly `EUR_*.npz` simulation files to obtain net cooling and net warming contrail flight fractions.
- `set4_impact.py` — Set 4 impact and valuation module computing global $\text{O}_3$ and $\text{PM}_{2.5}$ mortalities, $\text{GWP}_{100}$ climate impacts ($\text{tCO}_2\text{ eq}$), monetised environmental damages and BAU vs. SAF cost-benefit metrics.

## Environment Setup

Create and activate the Conda environment with the required dependencies:

```bash
conda create --name qaei -c conda-forge python=3.12 numpy scipy xarray netCDF4 pandas matplotlib cartopy pycontrails tqdm
conda activate qaei
