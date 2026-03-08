import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load scored data
scored = pd.read_csv("qb_value_scores.csv")

# Make sure types are correct
scored["SEASON"] = pd.to_numeric(scored["SEASON"], errors="coerce")
scored["PLAYS"] = pd.to_numeric(scored["PLAYS"], errors="coerce")
scored["CAP%"] = pd.to_numeric(scored["CAP%"], errors="coerce")
scored["value_over_pay"] = pd.to_numeric(scored["value_over_pay"], errors="coerce")

# Filter for 2025 season and 300+ snaps
plot_df = scored[
    (scored["SEASON"] == 2025) &
    (scored["PLAYS"] >= 300)
].copy()

# Top 10 value QBs for bar chart
top_qbs = plot_df.sort_values("value_over_pay", ascending=False).head(20)

# Create side-by-side graphs
fig, axs = plt.subplots(1, 2, figsize=(16, 7))


# Graph 1: Enhanced scatter
scatter = axs[0].scatter(
    plot_df["CAP%"],
    plot_df["value_over_pay"],
    c=plot_df["value_over_pay"],   # color by value
    cmap="coolwarm",
    s=140,                         # larger markers
    alpha=0.8,
    edgecolors="black",
    linewidths=0.5
)

# Horizontal line at 0
axs[0].axhline(0, color="red", linestyle="--", linewidth=2)


# QB labels
for _, row in plot_df.iterrows():
    axs[0].text(
        row["CAP%"] + 0.15,
        row["value_over_pay"] + 0.0005,
        row["NAME"],
        fontsize=5
    )

axs[0].set_title("2025 QB Value vs Cap % (300+ Snaps)")
axs[0].set_xlabel("QB Cap %")
axs[0].set_ylabel("Value Over Pay")

# Color bar
cbar = plt.colorbar(scatter, ax=axs[0])
cbar.set_label("Value Over Pay")

# -------------------------
# Graph 2: Bar chart
# -------------------------
axs[1].barh(
    top_qbs["NAME"],
    top_qbs["value_over_pay"]
)

axs[1].set_title("Top 10 2025 QB Contracts by Value")
axs[1].set_xlabel("Value Over Pay")
axs[1].invert_yaxis()

plt.tight_layout()
plt.show()