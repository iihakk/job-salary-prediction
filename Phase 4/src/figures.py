"""Figures for the Phase IV report (figures/*.pdf), all read from results/.

fig_network_study.pdf   top: CV R^2 of every hidden-layer size for the three activations, with the forest and
                        linear-regression lines; bottom: the designed network against the forest, fold by fold
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402

FIG = data.ROOT / "figures"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "font.family": "sans-serif", "pdf.fonttype": 42})
SIZES = ["16", "64", "256", "64+32", "128+64", "256+128", "512+256", "256+128+64", "512+256+128"]
P3 = json.load(open(data.PHASE3 / "results" / "reg_random_forest.json"))
P3_LINEAR = json.load(open(data.PHASE3 / "results" / "reg_linear_regression.json"))


def fig_network_study():
    arch = pd.read_csv(data.RESULTS / "arch.csv")
    arch[["size", "act"]] = arch.label.str.split(" ", expand=True)
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 3.1), gridspec_kw={"height_ratios": [1.2, 1], "hspace": 0.95})
    ax = axes[0]
    x = np.arange(len(SIZES))
    arch2 = pd.read_csv(data.RESULTS / "arch2.csv")
    arch2[["size", "act"]] = arch2.label.str.split(" ", expand=True)
    for act, color, marker, src in (("relu", BLUE, "o", arch), ("sigmoid", ORANGE, "^", arch2), ("tanh", AQUA, "s", arch2)):
        a = src[src.act == act].set_index("size").loc[SIZES]
        ax.plot(x, a.cv_r2, marker=marker, ms=3.2, lw=1, color=color, label={"relu": "ReLU", "tanh": "tanh", "sigmoid": "sigmoid"}[act])
    #sigmoid with the default weight decay: the setting that first made it look no better than linear regression
    a = arch[arch.act == "sigmoid"].set_index("size").loc[SIZES]
    ax.plot(x, a.cv_r2, marker="^", ms=2.4, lw=0.8, ls=":", color=ORANGE, alpha=0.75, label="sigmoid, weight decay on")
    ax.axhline(P3["cv_best_mean"], color=INK, lw=0.9, ls="--")
    ax.text(-0.3, P3["cv_best_mean"] - 0.0005, "random forest", color=INK, fontsize=6, ha="left", va="top")
    ax.axhline(P3_LINEAR["cv_best_mean"], color=INK2, lw=0.8, ls=":")
    ax.text(len(SIZES) - 0.55, P3_LINEAR["cv_best_mean"] + 0.0004, "linear regression", color=INK2, fontsize=6, ha="right", va="bottom")
    ax.set_xticks(x, SIZES, rotation=32, ha="right")
    ax.set_xlabel("units in the hidden layers")
    ax.set_ylabel("CV R² on log salary")
    ax.set_ylim(0.3935, 0.4145)
    ax.legend(loc="upper left", frameon=False, ncol=4, handlelength=1.5, columnspacing=0.8, handletextpad=0.4, bbox_to_anchor=(-0.02, 1.17))
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    cv = pd.read_csv(data.RESULTS / "final_cv.csv")
    k = json.load(open(data.RESULTS / "design.json"))["seeds"]
    net = cv[cv.networks == len(k)].groupby("fold").r2.mean()
    forest = pd.read_csv(data.RESULTS / "forest_cv.csv")
    f_oh = forest[forest.variant == "emb"].set_index("fold").r2      # same inputs as the designed network
    w = 0.36
    folds = np.arange(5)
    ax.bar(folds - w / 2, f_oh.loc[folds], w, color=INK2, label="random forest")
    ax.bar(folds + w / 2, net.loc[folds], w, color=BLUE, label="designed model")
    for i in folds:
        ax.text(i + w / 2, net.loc[i] + 0.0006, f"+{net.loc[i] - f_oh.loc[i]:.3f}", ha="center", va="bottom", fontsize=5.6, color=BLUE)
    ax.set_xticks(folds, [f"fold {i + 1}" for i in folds])
    ax.set_ylabel("R² on the held-out fold")
    ax.set_ylim(0.385, max(net.max(), f_oh.max()) + 0.014)
    ax.legend(loc="upper right", frameon=False, ncol=2, handlelength=1.2, columnspacing=1.0, borderaxespad=0.1)
    ax.grid(axis="x", visible=False)
    fig.savefig(FIG / "fig_network_study.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    fig_network_study()
    print("figures written to", FIG)
