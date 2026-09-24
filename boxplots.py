from pathlib import Path
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# -------------------------------------------------------
# Load data
# -------------------------------------------------------
file_path = Path(
    r"out\thermal_model\baseline_internal_gains\regression_coeff_baseline_internal_gains.csv"
)

df = pd.read_csv(file_path)

sns.set_theme(style="whitegrid")

meanprops = {
    "marker": "D",
    "markerfacecolor": "white",
    "markeredgecolor": "black",
    "markersize": 6,
}

os.makedirs("figures", exist_ok=True)

# =======================================================
# k1
# =======================================================

plt.figure(figsize=(4,5))

sns.boxplot(
    y=df["k1"],
    color="steelblue",
    notch=True,
    showmeans=True,
    meanprops=meanprops,
)

plt.title("k1")
plt.ylabel("Coefficient value")
plt.tight_layout()

plt.savefig("figures/k1_boxplot.pdf", bbox_inches="tight")
plt.savefig("figures/k1_boxplot.png", dpi=300, bbox_inches="tight")

plt.show()


# =======================================================
# k2 coefficients
# =======================================================

k2_cols = [
    "k2_east",
    "k2_west",
    "k2_northeast",
    "k2_southwest",
    "k2_north",
    "k2_south",
    "k2_northwest",
    "k2_southeast",
    "k2_roof",
    "k2_roof_north",
    "k2_roof_northeast",
    "k2_roof_east",
    "k2_roof_southeast",
    "k2_roof_south",
    "k2_roof_southwest",
    "k2_roof_west",
    "k2_roof_northwest",
]

df_long = df[k2_cols].melt(
    var_name="Coefficient",
    value_name="Value"
)

plt.figure(figsize=(15,6))

sns.boxplot(
    data=df_long,
    x="Coefficient",
    y="Value",
    color="darkorange",
    notch=True,
    showmeans=True,
    meanprops=meanprops,
)

plt.xticks(rotation=45, ha="right")
plt.ylabel("Coefficient value")
plt.xlabel("")
plt.title("Distribution of k2 coefficients")

plt.tight_layout()

plt.savefig("figures/k2_boxplots.pdf", bbox_inches="tight")
plt.savefig("figures/k2_boxplots.png", dpi=300, bbox_inches="tight")

plt.show()


# =======================================================
# k3
# =======================================================

plt.figure(figsize=(4,5))

sns.boxplot(
    y=df["k3"],
    color="mediumseagreen",
    notch=True,
    showmeans=True,
    meanprops=meanprops,
)

plt.title("k3")
plt.ylabel("Coefficient value")

plt.tight_layout()

plt.savefig("figures/k3_boxplot.pdf", bbox_inches="tight")
plt.savefig("figures/k3_boxplot.png", dpi=300, bbox_inches="tight")

plt.show()