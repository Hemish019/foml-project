"""Regenerate the report figure from the transcribed Colab checkpoints."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
with (root / "results/loss_checkpoints.csv").open(newline="") as stream:
    rows = list(csv.DictReader(stream))
steps = [int(row["step"]) for row in rows]
fig, ax = plt.subplots(figsize=(3.5, 2.35), constrained_layout=True)
ax.plot(steps, [float(row["training_loss"]) for row in rows], "o-", label="Training", linewidth=1.5, markersize=4)
ax.plot(steps, [float(row["validation_loss"]) for row in rows], "s--", label="Validation", linewidth=1.5, markersize=4)
ax.set_xlabel("Optimization step", fontsize=9)
ax.set_ylabel("Cross-entropy loss", fontsize=9)
ax.set_xticks(steps)
ax.tick_params(labelsize=8)
ax.grid(alpha=0.25)
ax.legend(fontsize=8, frameon=False)
fig.savefig(root / "report/figures/loss.pdf")
plt.close(fig)
