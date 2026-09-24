"""Presentation-ready plots for regression_coeff_<feature_set>.csv results.

Usage:
    python plot_regression_results.py path/to/regression_coeff_X.csv out_dir/

Produces:
    k1_k3_boxplots.png       -- boxplots for k1 and k3 (always, linear scale).
    k2_wall_cardinal.png     -- boxplots of k2_north/east/south/west, one
                                 figure, each boxplot with its own y-axis
                                 (linear scale, outliers hidden).
    k2_wall_ordinal.png      -- boxplots of k2_northeast/southeast/
                                 southwest/northwest, one figure, each
                                 boxplot with its own y-axis
                                 (linear scale, outliers hidden).
    k2_roof_cardinal.png     -- boxplots of k2_roof_north/east/south/west,
                                 one figure, each boxplot with its own
                                 y-axis (linear scale, outliers hidden).
    k2_roof_ordinal.png      -- boxplots of k2_roof_northeast/southeast/
                                 southwest/northwest, one figure, each
                                 boxplot with its own y-axis
                                 (linear scale, outliers hidden).
    k2_roof_flat.png         -- boxplot of flat k2_roof, separate figure.
    k2_compass.png           -- median (dot) + IQR (wedge) per compass
                                 orientation, wall/window and roof as
                                 separate polar subplots, LINEAR radial
                                 scale.
    k2_boxplot.png           -- simple single boxplot for k2 (linear
                                 scale), produced instead of everything
                                 above if the CSV has only one aggregated
                                 k2 column.
    k2_heatmap.png           -- building x orientation heatmap of k2
                                 magnitude (linear color scale), wall/
                                 window orientations only.

The k2 boxplots use a linear y-axis with outliers hidden so that a small
number of extreme values do not compress the central distribution into
a nearly flat line. Each orientation has its own y-axis, so orientations
with different magnitudes remain visually readable. The outliers are
still present in the underlying data; they are only omitted from the
visual boxplot.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

WALL_CARDINAL = ["north", "east", "south", "west"]
WALL_ORDINAL = ["northeast", "southeast", "southwest", "northwest"]
ROOF_CARDINAL = ["roof_north", "roof_east", "roof_south", "roof_west"]
ROOF_ORDINAL = ["roof_northeast", "roof_southeast", "roof_southwest", "roof_northwest"]

WALL_ORDER = ["north", "northeast", "east", "southeast",
              "south", "southwest", "west", "northwest"]
ROOF_ORDER = ["roof_north", "roof_northeast", "roof_east", "roof_southeast",
              "roof_south", "roof_southwest", "roof_west", "roof_northwest",
              "roof"]


def _orientation_boxplot_figure(df, names, title, out_path):
    present = [n for n in names if f"k2_{n}" in df.columns]

    if not present:
        return

    fig, axes = plt.subplots(
        1,
        len(present),
        figsize=(1.8 * len(present) + 1, 4.5),
        squeeze=False
    )

    axes = axes[0]

    for ax, n in zip(axes, present):
        values = df[f"k2_{n}"].dropna().values
        label = n.replace("roof_", "").replace("roof", "flat")

        ax.boxplot(
            values,
            showfliers=False
        )

        ax.set_xticklabels([label])
        ax.set_ylabel("k2 value")
        ax.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))

    fig.suptitle(title)

    fig.tight_layout()

    missing = [n for n in names if n not in present]

    if missing:
        fig.text(
            0.5,
            0.01,
            f"(not present in this dataset: {', '.join(missing)})",
            ha="center",
            fontsize=8,
            color="gray"
        )

    plt.savefig(
        out_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


def _compass_subplot(ax, df, order, title):
    present = [o for o in order if f"k2_{o}" in df.columns]

    n = len(present)

    if n == 0:
        ax.set_title(f"{title}\n(no data)")
        return

    angles = np.linspace(
        0,
        2 * np.pi,
        n,
        endpoint=False
    )

    meds, lo, hi = [], [], []

    for o in present:
        vals = df[f"k2_{o}"].dropna()

        meds.append(
            vals.median() if len(vals) else 0
        )

        lo.append(
            vals.quantile(0.25) if len(vals) else 0
        )

        hi.append(
            vals.quantile(0.75) if len(vals) else 0
        )

    meds, lo, hi = np.array(meds), np.array(lo), np.array(hi)

    width = 2 * np.pi / n * 0.8

    ax.bar(
        angles,
        hi - lo,
        bottom=lo,
        width=width,
        alpha=0.6,
        label="IQR (Q1-Q3)"
    )

    ax.scatter(
        angles,
        meds,
        color="black",
        zorder=5,
        s=20,
        label="Median"
    )

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)

    ax.set_xticks(angles)

    ax.set_xticklabels(
        [
            o.replace("roof_", "").replace("roof", "flat")
            for o in present
        ],
        fontsize=8
    )

    ax.set_title(
        title,
        fontsize=11,
        pad=15
    )


def make_plots(csv_path, out_dir):
    df = pd.read_csv(csv_path)

    out_dir = Path(out_dir)
    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    k2_cols = [
        c for c in df.columns
        if c.startswith("k2_") or c == "k2"
    ]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(9, 4)
    )

    fig.subplots_adjust(
        wspace=0.45
    )

    axes[0].boxplot(
        df["k1"].dropna()
    )

    axes[0].set_xticklabels(
        ["k1"]
    )

    axes[0].set_title(
        "k1 across buildings"
    )

    axes[1].boxplot(
        df["k3"].dropna()
    )

    axes[1].set_xticklabels(
        ["k3"]
    )

    axes[1].set_title(
        "k3 across buildings"
    )

    plt.savefig(
        out_dir / "k1_k3_boxplots.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    if len(k2_cols) <= 1:

        fig, ax = plt.subplots(
            figsize=(4, 4)
        )

        ax.boxplot(
            df[k2_cols[0]].dropna(),
            showfliers=False
        )

        ax.set_xticklabels(
            ["k2"]
        )

        ax.set_title(
            "k2 (aggregate solar term) across buildings"
        )

        ax.set_ylabel(
            "k2 value"
        )

        plt.savefig(
            out_dir / "k2_boxplot.png",
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

        return

    _orientation_boxplot_figure(
        df,
        WALL_CARDINAL,
        "Wall / window k2 -- cardinal orientations",
        out_dir / "k2_wall_cardinal.png"
    )

    _orientation_boxplot_figure(
        df,
        WALL_ORDINAL,
        "Wall / window k2 -- ordinal orientations",
        out_dir / "k2_wall_ordinal.png"
    )

    _orientation_boxplot_figure(
        df,
        ROOF_CARDINAL,
        "Roof k2 -- cardinal orientations",
        out_dir / "k2_roof_cardinal.png"
    )

    _orientation_boxplot_figure(
        df,
        ROOF_ORDINAL,
        "Roof k2 -- ordinal orientations",
        out_dir / "k2_roof_ordinal.png"
    )

    if "k2_roof" in df.columns:

        fig, ax = plt.subplots(
            figsize=(4, 4)
        )

        ax.boxplot(
            df["k2_roof"].dropna(),
            showfliers=False
        )

        ax.set_xticklabels(
            ["flat"]
        )

        ax.set_ylabel(
            "k2 value"
        )

        ax.set_title(
            "Flat roof k2 across buildings"
        )

        plt.savefig(
            out_dir / "k2_roof_flat.png",
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

    fig = plt.figure(
        figsize=(11, 5.5)
    )

    ax1 = fig.add_subplot(
        1,
        2,
        1,
        projection="polar"
    )

    ax2 = fig.add_subplot(
        1,
        2,
        2,
        projection="polar"
    )

    _compass_subplot(
        ax1,
        df,
        WALL_ORDER,
        "Wall / window k2 by orientation\n(bar = IQR, dot = median)"
    )

    _compass_subplot(
        ax2,
        df,
        ROOF_ORDER,
        "Roof k2 by orientation\n(bar = IQR, dot = median)"
    )

    ax1.legend(
        loc="lower left",
        bbox_to_anchor=(-0.1, -0.1),
        fontsize=8
    )

    plt.savefig(
        out_dir / "k2_compass.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    wall_cols = [
        f"k2_{o}"
        for o in WALL_ORDER
        if f"k2_{o}" in df.columns
    ]

    if wall_cols and "bldg_id" in df.columns:

        mat = df.set_index("bldg_id")[wall_cols]

        fig, ax = plt.subplots(
            figsize=(7, 6)
        )

        im = ax.imshow(
            mat.values,
            aspect="auto",
            cmap="viridis"
        )

        ax.set_xticks(
            range(len(wall_cols))
        )

        ax.set_xticklabels(
            [c.replace("k2_", "") for c in wall_cols],
            rotation=45,
            ha="right"
        )

        ax.set_yticks(
            range(len(mat))
        )

        ax.set_yticklabels(
            mat.index,
            fontsize=6
        )

        ax.set_title(
            "k2 (wall/window) per building x orientation"
        )

        fig.colorbar(
            im,
            ax=ax,
            label="k2 value"
        )

        plt.savefig(
            out_dir / "k2_heatmap.png",
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)


if __name__ == "__main__":
    csv_path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "regression_coeff_baseline_internal_gains.csv"
    )

    out_dir = (
        sys.argv[2]
        if len(sys.argv) > 2
        else "plots"
    )

    make_plots(
        csv_path,
        out_dir
    )

    print(
        f"Plots written to {out_dir}"
    )