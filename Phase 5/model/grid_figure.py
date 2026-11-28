"""Figure of the joint grid search: every combination as one dot, grouped by each of the five settings in turn."""
import ast
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
g = pd.read_csv(ROOT / "results" / "grid.csv")
choice = json.load(open(ROOT / "results" / "grid_choice.json"))
g["hidden"] = g["hidden"].map(lambda s: "-".join(str(x) for x in ast.literal_eval(s)))
panels = [("activation", "Activation", ["relu", "tanh"]), ("hidden", "Hidden layers", ["64", "128", "256", "512", "256-128"]),
          ("lr", "Learning rate", sorted(g.lr.unique())), ("weight_decay", "Weight decay", sorted(g.weight_decay.unique())),
          ("dropout", "Dropout", sorted(g.dropout.unique()))]
fig, axes = plt.subplots(1, 5, figsize=(11, 2.5), sharey=True, gridspec_kw={"width_ratios": [2, 5, 3, 4, 3]})
rng = np.random.default_rng(0)
lo = max(0.36, g.cv_r2.quantile(0.02) - 0.004)
for ax, (col, title, values) in zip(axes, panels):
    for i, v in enumerate(values):
        y = g.loc[g[col].astype(str) == str(v), "cv_r2"].to_numpy()
        ax.scatter(i + rng.uniform(-0.22, 0.22, len(y)), np.clip(y, lo, None), s=7, color="#a9c3ff", linewidths=0, alpha=0.9, zorder=2)
        ax.plot([i - 0.3, i + 0.3], [np.median(y)] * 2, color="#0b1b3a", lw=1.6, zorder=3)
    for lab, color, marker in [(choice["phase4_label"], "#0b1b3a", "o"), (choice["best_label"], "#2f6bff", "D")]:
        r = g[g.label == lab].iloc[0]
        ax.scatter([values.index(type(values[0])(r[col])) if not isinstance(values[0], str) else values.index(str(r[col]))], [r.cv_r2],
                   s=42, facecolor="white" if marker == "o" else color, edgecolor=color, linewidths=1.6, marker=marker, zorder=5)
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels([(f"{v:.5f}".rstrip("0").rstrip(".") or "0") if not isinstance(v, str) else v for v in values], fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    ax.set_xlim(-0.6, len(values) - 0.4)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("CV $R^2$ (one seed)", fontsize=9)
axes[0].set_ylim(lo - 0.001, g.cv_r2.max() + 0.002)
axes[-1].scatter([], [], s=42, facecolor="white", edgecolor="#0b1b3a", linewidths=1.6, label="Phase IV design")
axes[-1].scatter([], [], s=42, facecolor="#2f6bff", edgecolor="#2f6bff", marker="D", label="best of the grid")
axes[-1].plot([], [], color="#0b1b3a", lw=1.6, label="median")
axes[-1].legend(fontsize=7.5, frameon=False, loc="lower left")
plt.tight_layout(w_pad=0.6)
plt.savefig(ROOT / "report" / "fig_grid.pdf")
print("saved report/fig_grid.pdf")
