"""
diagnose_feature_correlation.py

Answers: "which of my regression features are correlated with which?"

The coefficients CSV can't tell you this -- correlation is a property of
the design matrix X (I_east, I_west, temp_diff_lag, ...) that each
building's regression was fit on, not of the fitted k's. This script
rebuilds that same X per building (identical construction to
compute_regression_coefficients in create_regression_coefficients_v6.py),
then reports the correlation structure two ways:

1. A feature x feature heatmap of the AVERAGE pairwise correlation,
   averaged across all buildings for which both features are applicable
   (a feature is "not applicable" to a building the same way it is in the
   regression: it's structurally zero for that building, e.g. no
   north-facing wall, so it's dropped from that building's X first).

2. A printed ranked list of the most correlated feature pairs, with how
   many buildings each average is based on.

High average correlation between two features (say |r| > 0.7) is the
concrete, checkable version of "these two coefficients can't be
individually identified" -- it's the reason a building's regression can
fit well overall (strong R^2, significant joint F-test) while individual
per-orientation coefficients come out with large standard errors / high
p-values: the optimizer can trade weight between correlated features
without changing the fit much, so each one's own estimate is noisy.

Usage:
    python diagnose_feature_correlation.py

Edit INPUT_DIR / TS_CONFIG / FEATURE_COLUMNS / N_BUILDINGS below to match
your setup, or import compute_feature_correlation_diagnostics directly.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from create_regression_coefficients_v6 import (
    create_building_timeseries,
    get_buildings_ids,
)


def _build_feature_matrix(df, required_columns):
    """Same construction compute_regression_coefficients uses to turn a
    building's timeseries df into the regression design matrix X,
    factored out here so the correlation diagnostic is guaranteed to
    match what the pipeline actually regresses on."""
    df = df.copy()
    df["cooling_load_w"] = df["cooling_load_w"].fillna(0)
    df["heating_load_w"] = df["heating_load_w"].fillna(0)
    df_lag = df.shift(1)

    X_dict = {}
    for feature_name, col_spec in required_columns.items():
        if isinstance(col_spec, list):
            if feature_name == "heat_minus_cool_w":
                X_dict[feature_name] = df_lag[col_spec[0]] - df_lag[col_spec[1]]
            elif feature_name == "internal_gains_minus_cool_w":
                net = df_lag[col_spec[0]].copy()
                for extra_col in col_spec[1:-1]:
                    net = net + df_lag[extra_col].fillna(0)
                net = net - df_lag[col_spec[-1]]
                X_dict[feature_name] = net
            elif feature_name == "temp_diff_lag":
                if col_spec[0] not in df_lag.columns or col_spec[1] not in df_lag.columns:
                    return None
                X_dict[feature_name] = df_lag[col_spec[0]] - df_lag[col_spec[1]]
        elif "lag" in feature_name:
            if col_spec not in df_lag.columns:
                return None
            X_dict[feature_name] = df_lag[col_spec]
        else:
            if col_spec not in df.columns:
                return None
            X_dict[feature_name] = df[col_spec]

    X = pd.DataFrame(X_dict).dropna()
    return X if X.shape[0] >= 2 else None


def compute_feature_correlation_diagnostics(all_ts_dict, required_columns):
    """
    Returns (avg_corr, n_buildings, max_abs_corr): three feature x feature
    DataFrames.
      avg_corr      - mean Pearson correlation across buildings where both
                       features are applicable (non-constant) for that
                       building's own regression.
      n_buildings   - how many buildings each avg_corr cell is based on.
      max_abs_corr  - the largest |correlation| seen for that pair, in case
                       one or two buildings are an extreme outlier the
                       average would hide.
    """
    cols = list(required_columns.keys())
    sum_corr = pd.DataFrame(0.0, index=cols, columns=cols)
    n_pairs = pd.DataFrame(0, index=cols, columns=cols)
    max_abs_corr = pd.DataFrame(0.0, index=cols, columns=cols)

    for bldg_id, df in all_ts_dict.items():
        X = _build_feature_matrix(df, required_columns)
        if X is None:
            continue

        # Same "applicable" filter the regression itself uses: drop
        # columns that are structurally zero (e.g. no wall in that
        # orientation) for this building before computing correlations.
        keep_mask = (X != 0).any(axis=0)
        X = X.loc[:, keep_mask]
        if X.shape[1] < 2:
            continue

        corr = X.corr()
        for i in corr.columns:
            for j in corr.columns:
                val = corr.loc[i, j]
                if pd.isna(val):
                    continue
                sum_corr.loc[i, j] += val
                n_pairs.loc[i, j] += 1
                if abs(val) > abs(max_abs_corr.loc[i, j]):
                    max_abs_corr.loc[i, j] = val

    with np.errstate(invalid="ignore", divide="ignore"):
        avg_corr = sum_corr / n_pairs
    return avg_corr, n_pairs, max_abs_corr


def plot_correlation_heatmap(avg_corr, n_buildings, save_path, min_n=3):
    """Heatmap of average correlation; cells backed by fewer than
    min_n buildings are grayed out as unreliable rather than plotted
    as if they were solid estimates."""
    mat = avg_corr.copy()
    mat[n_buildings < min_n] = np.nan
    masked = np.ma.masked_invalid(mat.values)

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="lightgray")

    fig, ax = plt.subplots(figsize=(max(10, len(mat) * 0.5), max(8, len(mat) * 0.5)))
    im = ax.imshow(masked, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(mat.columns)))
    ax.set_xticklabels(mat.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(mat.index)))
    ax.set_yticklabels(mat.index, fontsize=8)
    ax.set_title(f"Average pairwise feature correlation across buildings\n(gray = fewer than {min_n} buildings had both features applicable)")
    fig.colorbar(im, ax=ax, label="avg. correlation")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved {save_path}")


def print_top_correlated_pairs(avg_corr, n_buildings, top_n=20, min_n=3):
    pairs = []
    cols = avg_corr.columns
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            n = n_buildings.loc[a, b]
            if n < min_n:
                continue
            pairs.append((a, b, avg_corr.loc[a, b], n))
    pairs.sort(key=lambda x: abs(x[2]), reverse=True)

    print(f"\nTop {top_n} most correlated feature pairs (avg across applicable buildings):")
    for a, b, r, n in pairs[:top_n]:
        print(f"  {a:28s} <-> {b:28s}  avg r = {r:+.2f}   (n={int(n)} buildings)")


if __name__ == "__main__":
    # ---- Edit to match your setup ----
    current_path = Path(__file__).resolve()
    parent_dir = current_path.parents[0]
    input_dir = parent_dir / "in"
    output_dir = parent_dir / "out"

    ts_config = {
        "indoor_temp_key": "out.indoor_temperature.conditioned_space..c",
        "cooling_load_key": "out.load.cooling.energy_delivered..kbtu",
        "heating_load_key": "out.load.heating.energy_delivered..kbtu",
    }

    FEATURE_COLUMNS = {
        "temp_diff_lag": ["outdoor_temp_c", "indoor_temp_c"],
        "I_east": "I_east", "I_west": "I_west",
        "I_northeast": "I_northeast", "I_southwest": "I_southwest",
        "I_north": "I_north", "I_south": "I_south",
        "I_northwest": "I_northwest", "I_southeast": "I_southeast",
        "I_roof": "I_roof",
        "I_roof_north": "I_roof_north", "I_roof_northeast": "I_roof_northeast",
        "I_roof_east": "I_roof_east", "I_roof_southeast": "I_roof_southeast",
        "I_roof_south": "I_roof_south", "I_roof_southwest": "I_roof_southwest",
        "I_roof_west": "I_roof_west", "I_roof_northwest": "I_roof_northwest",
        "internal_gains_minus_cool_w": [
            "heating_load_w", "lighting_gain_w", "equipment_gain_w",
            "dhw_gain_w", "people_gain_w", "cooling_load_w",
        ],
    }

    # Correlation structure is a property of the features, not of any one
    # building -- you don't need every building to see it clearly. Cap
    # the sample for speed; raise/remove the cap for a fuller picture.
    N_BUILDINGS = 30
    bldg_ids = get_buildings_ids()[:N_BUILDINGS]

    ts_dict = create_building_timeseries(
        bldg_ids=bldg_ids,
        input_dir=input_dir,
        output_dir=output_dir,
        ts_config=ts_config,
        save_outputs=False,
        skip_missing_weather=True,
    )

    avg_corr, n_buildings, max_abs_corr = compute_feature_correlation_diagnostics(
        ts_dict, FEATURE_COLUMNS
    )

    diag_dir = output_dir / "thermal_model" / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    avg_corr.to_csv(diag_dir / "feature_correlation_avg.csv")
    n_buildings.to_csv(diag_dir / "feature_correlation_n.csv")
    max_abs_corr.to_csv(diag_dir / "feature_correlation_max_abs.csv")

    plot_correlation_heatmap(avg_corr, n_buildings, diag_dir / "feature_correlation_heatmap.png")
    print_top_correlated_pairs(avg_corr, n_buildings)