"""Draw a 2-D KD-tree partition for the presentation.

Run from the project folder:  python figures/kd_tree_diagram.py
Saves figures/kd_tree_diagram.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(7)
points = rng.uniform(0, 10, size=(40, 2))
query = np.array([6.0, 4.0])

MAX_DEPTH = 4
# One colour and line width per tree level: first split is thickest
COLORS = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd"]
WIDTHS = [3.0, 2.4, 1.8, 1.3]

fig, ax = plt.subplots(figsize=(7, 7))
query_leaf = None


def split(pts, box, depth):
    """Split at the median along x (even depth) or y (odd depth), then recurse."""
    global query_leaf
    x0, x1, y0, y1 = box
    if depth == MAX_DEPTH or len(pts) < 2:
        if x0 <= query[0] <= x1 and y0 <= query[1] <= y1:
            query_leaf = box
        return

    axis = depth % 2
    pts = pts[np.argsort(pts[:, axis])]
    m = len(pts) // 2
    value = pts[m, axis]
    style = dict(color=COLORS[depth], lw=WIDTHS[depth], zorder=2)

    if axis == 0:   # vertical line
        ax.plot([value, value], [y0, y1], **style)
        split(pts[:m], (x0, value, y0, y1), depth + 1)
        split(pts[m:], (value, x1, y0, y1), depth + 1)
    else:           # horizontal line
        ax.plot([x0, x1], [value, value], **style)
        split(pts[:m], (x0, x1, y0, value), depth + 1)
        split(pts[m:], (x0, x1, value, y1), depth + 1)


split(points, (0, 10, 0, 10), 0)

# Highlight the cell (leaf) the query falls into
x0, x1, y0, y1 = query_leaf
ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0,
                           color="#ffdd57", alpha=0.45, zorder=1))

ax.scatter(points[:, 0], points[:, 1], s=45, color="black", zorder=3, clip_on=False)
ax.scatter(*query, s=320, marker="*", color="#ff7f0e",
           edgecolor="black", zorder=4, label="Query")

# Legend entries for the split levels
for d in range(MAX_DEPTH):
    direction = "vertical (split on x)" if d % 2 == 0 else "horizontal (split on y)"
    ax.plot([], [], color=COLORS[d], lw=WIDTHS[d], label=f"Level {d + 1}: {direction}")

ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks([])
for spine in ax.spines.values():
    spine.set_linewidth(1.5)
ax.set_title("KD-tree: split at the median, alternating x and y", fontsize=14)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2,
          frameon=False, fontsize=10)

out = Path(__file__).with_suffix(".png")
fig.savefig(out, dpi=200, bbox_inches="tight")
print("Saved", out)
