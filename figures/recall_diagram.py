"""Draw a recall@10 example for the presentation.

Run from the project folder:  python figures/recall_diagram.py
Saves figures/recall_diagram.png
"""
from pathlib import Path

import matplotlib.pyplot as plt

true_ids = [12, 7, 33, 4, 21, 9, 15, 40, 2, 28]
found_ids = [12, 7, 33, 4, 50, 9, 15, 40, 18, 28]   # 2 wrong (example method)

GREEN, RED, GREY = "#2ca02c", "#d62728", "#7f7f7f"

fig, ax = plt.subplots(figsize=(10, 3.2))
ax.set_xlim(-2.6, 10)
ax.set_ylim(-0.9, 2.3)
ax.axis("off")


def row(ids, y, label, colors):
    ax.text(-0.3, y + 0.4, label, ha="right", va="center", fontsize=13, weight="bold")
    for i, (pid, c) in enumerate(zip(ids, colors)):
        ax.add_patch(plt.Rectangle((i, y), 0.85, 0.8, color=c, alpha=0.85))
        ax.text(i + 0.425, y + 0.4, f"#{pid}", ha="center", va="center",
                color="white", fontsize=12, weight="bold")


row(true_ids, 1.2, "True top-10\n(brute force)", [GREY] * 10)
row(found_ids, 0.0, "Method\nreturns",
    [GREEN if p in true_ids else RED for p in found_ids])

hits = sum(p in true_ids for p in found_ids)
ax.text(5, -0.55, f"Recall@10 = {hits} correct / 10 = {hits / 10:.1f}",
        ha="center", va="center", fontsize=15, weight="bold")

out = Path(__file__).with_suffix(".png")
fig.savefig(out, dpi=200, bbox_inches="tight")
print("Saved", out)
