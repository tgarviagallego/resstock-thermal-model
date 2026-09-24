"""Per-building diagnostic study from a regression_coeff_<feature_set>.csv.

Answers: "why does this building have the R2 it has?" using only columns
already present in the results CSV (no raw per-timestep timeseries
needed). In particular, it recovers the building's implied target
variance (ss_tot) from mse/r_squared/n_obs, since R2 alone conflates
"model doesn't fit" with "this building's indoor temperature barely
moves in the first place" -- two very different situations that look
identical if you only look at R2.

Usage:
    python study_building.py path/to/regression_coeff_X.csv --bldg_id 41805
    python study_building.py path/to/regression_coeff_X.csv --lowest_r2
"""

import argparse
import numpy as np
import pandas as pd


def add_implied_target_stats(df):
    """Recovers each building's implied target variance from mse/r2/n_obs.

    mean_squared_error (mse) = ss_res / n_obs, and r_squared = 1 - ss_res/ss_tot,
    so ss_tot = ss_res / (1 - r_squared) = mse * n_obs / (1 - r_squared).
    This lets you tell apart a building with a genuinely bad fit from one
    whose target (T_in(t) - T_in(t-1)) simply has very little variance to
    explain in the first place -- both show low R2, but only the first is
    actually a modeling problem.

    Args:
        df: Results DataFrame with at least mse, r_squared, n_obs columns.

    Returns:
        The same DataFrame with three new columns added: ss_res, ss_tot_implied,
        target_std_implied (approx. std of the per-timestep temperature change),
        and rmse.
    """
    df = df.copy()
    df["ss_res"] = df["mse"] * df["n_obs"]
    df["ss_tot_implied"] = df["ss_res"] / (1 - df["r_squared"])
    df["target_std_implied"] = np.sqrt(df["ss_tot_implied"] / df["n_obs"])
    df["rmse"] = np.sqrt(df["mse"])
    return df


def study_building(df, bldg_id):
    """Prints a full diagnostic report for one building.

    Args:
        df: Results DataFrame, already passed through add_implied_target_stats.
        bldg_id: The building id to report on (must exist in df["bldg_id"]).
    """
    row = df.loc[df["bldg_id"] == bldg_id]
    if row.empty:
        print(f"bldg_id {bldg_id} not found in results.")
        return
    row = row.iloc[0]

    print(f"=== Building {bldg_id} ===")
    print(f"r_squared:            {row['r_squared']:.4f}")
    print(f"mse:                  {row['mse']:.3e}")
    print(f"rmse:                 {row['rmse']:.3e}")
    print(f"n_obs:                {row['n_obs']:.0f}   nw_lags: {row['nw_lags']:.0f}")
    print(f"cond_number:          {row['cond_number']:.1f}")
    print(f"target_std_implied:   {row['target_std_implied']:.3e}  "
          "(approx std of T_in(t)-T_in(t-1) for this building)")
    print()
    print("--- rank among all buildings (1 = best) ---")
    print(f"rmse rank:       {int(df['rmse'].rank()[row.name]):d} / {len(df)}  (lower rmse = better)")
    print(f"target_std rank: {int(df['target_std_implied'].rank()[row.name]):d} / {len(df)}  "
          "(lower = less inherent variability to explain)")
    print(f"r_squared rank:  {int(df['r_squared'].rank()[row.name]):d} / {len(df)}")
    print()

    print("--- joint / group significance ---")
    for col in ["f_pval_all", "f_pval_k2_walls_windows", "f_pval_k2_roof"]:
        if col in row.index:
            print(f"{col:28s} {row[col]:.4g}")
    print()

    print("--- per-coefficient estimate, significance, boundary status ---")
    k2_names = sorted(c[2:] for c in df.columns if c.startswith("t_k2_"))
    for name in ["k1"] + k2_names + ["k3"]:
        val = row.get(name)
        se = row.get(f"se_{name}")
        t = row.get(f"t_{name}")
        p = row.get(f"p_{name}")
        active = row.get(f"active_constraint_{name}")
        if val is None or (isinstance(val, float) and np.isnan(val)):
            print(f"{name:20s} NaN (structurally absent for this building)")
            continue
        t_str = f"{t:.3f}" if t is not None and not np.isnan(t) else "nan"
        p_str = f"{p:.3f}" if p is not None and not np.isnan(p) else "nan"
        flag = " [BOUNDARY -- se/t/p not meaningful]" if active else ""
        print(f"{name:20s} {val:.3e}  se={se:.3e}  t={t_str}  p={p_str}{flag}")
    print()
    print(f"dropped_features: {row.get('dropped_features', '')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path")
    parser.add_argument("--bldg_id", type=int, default=None,
                         help="Building id to study. Omit to use --lowest_r2 instead.")
    parser.add_argument("--lowest_r2", action="store_true",
                         help="Study whichever building has the minimum r_squared.")
    args = parser.parse_args()

    df = pd.read_csv(args.csv_path)
    df = add_implied_target_stats(df)

    if args.bldg_id is not None:
        study_building(df, args.bldg_id)
    else:
        bldg_id = int(df.loc[df["r_squared"].idxmin(), "bldg_id"])
        print(f"(lowest r_squared building: {bldg_id})\n")
        study_building(df, bldg_id)


if __name__ == "__main__":
    main()