# Explaining a neural surrogate of EnergyPlus for the thermal coefficients of Texas buildings

Final project of *Explainable Artificial Intelligence* (Comillas, 2026/2027). The written report is in
`docs/report/report.pdf` (source: `docs/report/report.tex`). This repository has the code to reproduce
the model, the explanations and the figures of the report.

## Goal

EnergyPlus (through OpenStudio-HPXML) simulates the indoor temperature and the heating and cooling loads
of a building, but it takes a long time to run even for a single building. From those simulated time
series, a small thermal model is fitted per building, giving three coefficients **k1, k2, k3**.

The project trains a **surrogate**, one multilayer perceptron (MLP) that predicts `(k1, k2, k3)` directly
from the attributes of the building, and then uses explainability techniques (SHAP, grouped permutation
importance and sanity checks) to check whether the network has learned physically plausible relationships.

```
 building description + weather + gains ──► EnergyPlus ──► Q_heat, Q_cool, T_in ──► fit ──► k1, k2, k3
 building attributes ─────────────────────► MLP (surrogate) ─────────────────────────────► k1, k2, k3
```

**Rule for the model inputs:** only attributes that are *inputs* of EnergyPlus-OpenStudio-HPXML may be
used. Anything that EnergyPlus (or the ResStock workflow) *computes* is an output and is excluded:
heating and cooling loads, indoor temperature, energy consumption and the autosized HVAC capacities
(`out.params.*`).

## Thermal model and targets

For every building, with 15-minute data:

```
T_in(t) - T_in(t-1) = k1 * [T_out(t-1) - T_in(t-1)]
                    + k2 * Q_rad(t)
                    + k3 * Q_net(t-1)             with k1, k2, k3 >= 0
```

- `Q_rad(t)` = sum over exterior walls (HPXML gross area, windows included) and roof faces of
  `area * irradiance on that surface` (isotropic diffuse sky model, DNI/DHI from the weather file). A
  single k2 is used: per-orientation coefficients are not identifiable (see `docs/notas.md`).
- `Q_net` = heating load + internal gains (lighting, 90 % of plug loads, people) - cooling load.
- Coefficients are fitted with bounded least squares (`scipy.optimize.lsq_linear`) following Talu (2026).
  Buildings with no heating or cooling load at all (k3 undefined) are dropped.
- Result: **42,825 Texas buildings** (3 of the 42,828 are dropped), one row each, in
  `out/features/building_attributes.csv`.

## Data

ResStock 2025 Release 1 (AMY 2018), Texas, `upgrade=0`, downloaded from the OEDI S3 bucket
(`oedi-data-lake`, no credentials needed) by the scripts in `src/get_data/`.

> **Disk space:** the full download takes about **380 GB** (`in/hpxml` about 120 GB and
> `out/consumption_files` about 260 GB). You do **not** need it to run the explanations: the files that
> are versioned (see below) are enough.

| Path | Content | Versioned |
|---|---|---|
| `in/TX_upgrade0.parquet` | ResStock metadata: one row per building with the sampled characteristics (`in.*`). | yes |
| `in/hpxml/bldg<id>-up00/` | EnergyPlus inputs per building: `home.xml` (HPXML), `in.idf`, `in.osm`, `in.schedules.csv`. | no |
| `in/TX_weather_data/` | Hourly weather CSV of a subset of stations. | no |
| `out/consumption_files/<id>-0.parquet` | 15-minute simulation results and weather per building (only used to build the labels). | no |
| `out/thermal_model/` | Regression coefficients per building (labels). | no |
| `out/features/building_attributes.csv` | One row per building: 182 attributes plus the labels k1, k2, k3. | yes |
| `out/models/nn/` | Trained MLP, metrics, hyperparameters and explanation tables (`explain/`). | yes |

## Input attributes

There are 223 candidate attributes: 106 from the ResStock metadata (`in.*`), 104 from the HPXML files
(`hpxml.*`, extracted by `extract_hpxml_attributes.py`) and 13 climate descriptors of the weather file
(`climate.*`, extracted by `extract_climate_attributes.py`). We discard 34 of them
(`feature_groups.DROPPED_FEATURES`): county and city (identifiers that let the model memorize places),
and appliances, lighting, water heating and miscellaneous equipment, which only determine how much heat
is generated inside the building. Seven more are constant for all the buildings and are removed when
the data is loaded. This leaves **182 attributes** in five groups:

| Group | Attributes | Content |
|---|---|---|
| Envelope | 141 | Geometry, insulation, windows, roof, infiltration and neighbors (39 from ResStock) and exact areas, UA, R/U values, absorptance, SHGC and shading by orientation (102 from HPXML). |
| HVAC | 14 | Type, efficiency, fuel and ducts of the heating and cooling equipment. |
| Thermostat | 10 | Setpoints, night setbacks (offset and period) and unavailable days. |
| Climate | 13 | Degree-days, mean, winter and summer temperature, humidity, wind and mean solar irradiance. |
| Household | 4 | Bedrooms, occupants and plug loads. |

Nothing comes from simulation outputs. The HPXML extraction writes 0 when a building does not have an
element (for example, no exposed roof). This is correct for an area but not for properties such as the
roof absorptance; the report discusses the consequences (the network uses those zeros to recognize
apartments without roof).

## Model and main results

One MLP with three outputs: 3 hidden layers of 128 units (Linear, batch normalization, SiLU and dropout),
388 inputs after one-hot encoding, AdamW and mean squared error on the standardized targets.
Hyperparameters were tuned with Optuna (50 trials, validation loss only). The split is random by
building (70 / 15 / 15, seed 42); the validation set drives early stopping and tuning, and the test set
is only used for the final metrics.

| Target | R2 train | R2 val | R2 test | Spearman test |
|---|---|---|---|---|
| k1 | 0.974 | 0.927 | 0.922 | 0.958 |
| k2 | 0.982 | 0.852 | 0.841 | 0.901 |
| k3 | 0.976 | 0.891 | 0.893 | 0.954 |

Training is not bit-for-bit deterministic: differences below about 0.01 in R2 (0.02 in k2) are within
the noise of training.

## Explainability analysis

Done in `notebooks/explain_mlp.ipynb`, in the same order as Sections 5 and 6 of the report:

1. **Global explanations:** SHAP (permutation explainer, since the network is not a tree model) by group
   and by attribute, and grouped permutation importance.
2. **Local explanation:** SHAP waterfall of one building (the first of a random sample of test buildings).
3. **Sanity checks:** faithfulness (shuffling the attributes SHAP ranks first) and model parameter
   randomization (Adebayo et al., 2018).
4. **Actionable use:** retraining the network with the 40 and 20 most important attributes (ranking
   computed on validation buildings), and the envelope attributes that matter the most inside the full
   model.

The figures of the report are saved to `docs/report/figures/` by the notebooks, and the tables are saved
as CSV files to `out/models/nn/explain/`.

## Repository layout

| Path | Purpose |
|---|---|
| `src/get_data/` | Download consumption files, HPXML zips and weather files. |
| `src/create_regression_coefficients.py` | Builds the time series per building and fits k1, k2, k3. |
| `src/study_building.py`, `src/plot_regression_results.py` | Diagnostics and plots of the regression. |
| `src/extract_hpxml_attributes.py`, `src/extract_climate_attributes.py` | HPXML and climate attributes. |
| `src/build_building_attributes.py` | One-row-per-building table of attributes plus the labels. |
| `src/feature_groups.py` | Groups of attributes and the ones that never enter the models. |
| `src/nn_utils.py`, `src/tune_nn.py`, `src/train_nn.py` | MLP: data handling, Optuna tuning, training. |
| `src/explain_mlp.py` | Explainability tools used by `notebooks/explain_mlp.ipynb`. |
| `src/train_xgb.py`, `src/tune_xgb.py` | XGBoost baseline (one model per target). |
| `src/metrics_utils.py` | R2, MAE, RMSE, Spearman, quartile accuracy. |
| `notebooks/explain_mlp.ipynb` | **Main notebook:** explanations of the MLP and figures of the report. |
| `notebooks/coefficient_histograms.ipynb` | Histograms of k1, k2 and k3 (figure of the report). |
| `notebooks/study_attributes.ipynb` | Study of the attributes. |
| `docs/` | Notes (`notas.md`), the ResStock technical reference guide, attribute tables and the report. |

## Installation

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer. From the root of the
repository:

```
uv sync
```

This creates `.venv` with the exact versions of `uv.lock`. Select that environment as the kernel to run
the notebooks (for example in VS Code), or start Jupyter with
`uv run --with jupyterlab jupyter lab`.

- **Without uv:** `python -m venv .venv`, activate it and run `pip install -r requirements.txt`.
- **GPU:** `torch` is installed from PyPI (CPU on Windows and macOS). Training and tuning use the GPU
  when CUDA is available; to get it, install the CUDA build after `uv sync`, for example
  `uv pip install torch --index-url https://download.pytorch.org/whl/cu128`. After that, run the commands
  with `uv run --no-sync` (otherwise uv restores the CPU build).

## How to run

### Option A: explanations only (no download, a few minutes)

The versioned files (`out/features/building_attributes.csv` and the trained network in `out/models/nn/`)
are enough. Open `notebooks/explain_mlp.ipynb` and run all the cells **in order**. The notebook must be
run from the folder `notebooks/`. The slowest cells (SHAP, the randomization test and the retraining)
take a few minutes. It writes the tables to `out/models/nn/explain/` and the figures to
`docs/report/figures/`.

`notebooks/coefficient_histograms.ipynb` reads the coefficients from `out/thermal_model/`, which is
generated in step 2 of option B.

### Option B: the whole pipeline from the raw data (needs about 380 GB)

Commands from `src/`:

```
# 1. Data (S3, no credentials needed)
uv run python get_data/download_data_resstock.py
uv run python get_data/download_hpxml.py
uv run python get_data/download_weather_files.py

# 2. Labels: k1, k2, k3 for every building (out/thermal_model/)
uv run python create_regression_coefficients.py

# 3. Attributes
uv run python extract_hpxml_attributes.py          # out/features/hpxml_attributes.csv
uv run python extract_climate_attributes.py        # out/features/climate_attributes.csv
uv run python build_building_attributes.py         # out/features/building_attributes.csv

# 4. MLP
uv run python tune_nn.py --n-trials 50             # Optuna, validation loss only
uv run python train_nn.py --params ../out/models/nn/best_params.json
uv run tensorboard --logdir ../out/models          # training curves
```

Then run `notebooks/explain_mlp.ipynb` (and `coefficient_histograms.ipynb`) as in option A.

### The report

```
cd docs/report
latexmk -pdf report.tex
```

## References

- ResStock Technical Reference Guide 2025.1 (`docs/`).
- OpenStudio-HPXML workflow inputs: https://openstudio-hpxml.readthedocs.io/en/latest/workflow_inputs.html
- *The National Solar Radiation Data Base* (2018, `docs/`): describes the DNI/DHI data of the weather files.
- O. Talu (2026), thesis on load flexibility under residential heating electrification in Texas (thermal model).
- Full bibliography of the report in `docs/report/report.tex`.
