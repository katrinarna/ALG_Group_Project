"""Curse-of-dimensionality figure for the presentation, using the project data.

For each dimension d (first d coordinates, as in notebook 04) we compare the
distance to the 10th nearest neighbour with the median distance to all
database points. When the ratio approaches 1, the nearest neighbours are
barely closer than a typical point, so a KD-tree cannot prune anything.

Run from the project folder:  python figures/distance_concentration.py
Saves figures/distance_concentration.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist

DATA_DIR = Path("wikipedia_nn_data")
X = np.load(DATA_DIR / "embeddings.npy")
Q = np.load(DATA_DIR / "queries.npy")

K = 10
dimensions = [2, 4, 8, 16, 32, 64, 128, 256, 384]
hist_dims = [2, 16, 384]
COLORS = {2: "#2ca02c", 16: "#ff7f0e", 384: "#d62728"}

ratios = []        # mean (10th-NN distance / median distance) per dimension
hist_data = {}     # normalised distances for the histogram panels

for d in dimensions:
    Xd = X[:, :d]
    per_query = []
    # Process queries in chunks to limit memory use
    for start in range(0, len(Q), 100):
        D = cdist(Q[start:start + 100, :d], Xd)
        median = np.median(D, axis=1, keepdims=True)
        kth = np.partition(D, K - 1, axis=1)[:, K - 1:K]
        per_query.append((kth / median).ravel())
        if d in hist_dims and start == 0:
            # Distances from the first 20 queries, divided by each query's median
            hist_data[d] = (D[:20] / median[:20]).ravel()
    ratios.append(np.concatenate(per_query).mean())
    print(f"d={d:>3}: 10th-NN / median = {ratios[-1]:.3f}")

ratio_by_d = dict(zip(dimensions, ratios))

# ------------------------------------------------------------------ figure
fig = plt.figure(figsize=(13, 5.6))
grid = fig.add_gridspec(3, 2, width_ratios=[1, 1.15], hspace=0.35, wspace=0.22)

# Left: histograms of distances for three dimensions
bins = np.linspace(0, 2, 81)
for row, d in enumerate(hist_dims):
    ax = fig.add_subplot(grid[row, 0])
    ax.hist(hist_data[d], bins=bins, color=COLORS[d], alpha=0.8)
    ax.axvline(ratio_by_d[d], color="black", ls="--", lw=1.8)
    ax.axvline(1, color="grey", ls=":", lw=1.2)
    ax.set_yticks([])
    ax.set_xlim(0, 2)
    ax.text(0.98, 0.78, f"d = {d}", transform=ax.transAxes, ha="right",
            fontsize=13, weight="bold", color=COLORS[d])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    if row == 0:
        ax.set_title("Distances from a query to all 50,000 points", fontsize=13)
        ax.annotate("10th nearest\nneighbour", xy=(ratio_by_d[d], 0.55),
                    xycoords=("data", "axes fraction"), xytext=(0.35, 0.45),
                    textcoords="axes fraction", fontsize=10,
                    arrowprops=dict(arrowstyle="->", lw=1.2))
    if row == len(hist_dims) - 1:
        ax.set_xlabel("Distance ÷ median distance", fontsize=11)
    else:
        ax.set_xticklabels([])

# Right: ratio vs dimension
ax = fig.add_subplot(grid[:, 1])
ax.plot(dimensions, ratios, "o-", color="#1f77b4", lw=2.5, ms=7)
for d in hist_dims:
    ax.plot(d, ratio_by_d[d], "o", ms=11, color=COLORS[d], zorder=3)
ax.axhline(1, color="grey", ls=":", lw=1.2)
ax.text(2.1, 0.96, "neighbours as far away as a typical point", fontsize=10,
        color="grey", va="top")
ax.axvspan(32, 384, color="#d62728", alpha=0.06)
ax.text(110, 0.12, "KD-tree slower than\nbrute force (d ≥ 32)", ha="center",
        fontsize=11, color="#d62728")
ax.set_xscale("log", base=2)
ax.set_xticks(dimensions, dimensions)
ax.set_ylim(0, 1.05)
ax.set_xlabel("Dimensions", fontsize=11)
ax.set_ylabel("10th-NN distance ÷ median distance", fontsize=11)
ax.set_title("Nearest neighbours stop being 'near'", fontsize=13)
ax.grid(alpha=0.25)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)

out = Path(__file__).with_suffix(".png")
fig.savefig(out, dpi=200, bbox_inches="tight")
print("Saved", out)
