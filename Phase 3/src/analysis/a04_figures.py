"""Figures for the report (figures/*.pdf), all from the results files.

fig_models.pdf          every model: CV mean +- spread and test score, with baseline and ceiling lines
fig_tuning.pdf          how the main settings move the CV score (KNN k / distance, trees, MLP)
fig_learning_curve.pdf  test score vs number of training rows
fig_confusion.pdf       row-normalised confusion: random forest regression (binned) vs logistic regression
fig_mlp_updates.pdf     training error per pass: stochastic vs batch updates (Lec 7), and test accuracy
                        after every stochastic pass for two seeds
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from a01_summary import NAMES  # noqa: E402
from common import CLASS_NAMES, RESULTS, ROOT  # noqa: E402

FIG = ROOT / "figures"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "font.family": "sans-serif", "pdf.fonttype": 42})


def model_panel(ax, task, ceiling, base):
    d = pd.read_csv(RESULTS / f"summary_{task}.csv")
    d = d[d.family != "baseline"].sort_values("cv_mean")
    y = np.arange(len(d))
    test_col = "test_r2" if task == "regression" else "test_accuracy"
    ax.errorbar(d.cv_mean, y, xerr=d.cv_std, fmt="o", ms=3.2, color=BLUE, ecolor=BLUE, elinewidth=1, capsize=1.5, label="CV mean ± spread")
    ax.plot(d[test_col], y, "D", ms=3, color=ORANGE, label="test")
    ax.axvline(ceiling, color=INK2, lw=0.8, ls="--")
    ax.text(ceiling, len(d) - 0.4, " ceiling", color=INK2, fontsize=6, va="center")
    if base is not None:
        ax.axvline(base, color=INK2, lw=0.8, ls=":")
        ax.text(base, len(d) - 0.4, " baseline", color=INK2, fontsize=6, va="center")
    ax.set_yticks(y, d.model)
    ax.set_xlabel("R² on log salary" if task == "regression" else "accuracy (4 classes)")
    ax.set_title("Regression" if task == "regression" else "Classification", loc="left", color=INK)
    ax.grid(axis="y", visible=False)


def fig_models():
    ceil = json.load(open(RESULTS / "ceiling.json"))["ceiling_train_in_sample"]
    base = json.load(open(RESULTS / "cls_majority_baseline.json"))["test"]["accuracy"]
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 5.6), gridspec_kw={"height_ratios": [11, 19]})
    model_panel(axes[0], "regression", ceil["r2"], None)
    axes[0].set_xlim(0.2, 0.52)
    model_panel(axes[1], "classification", ceil["accuracy"], base)
    axes[1].set_xlim(0.27, 0.5)
    #legend above both panels, so it never covers a point
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIG / "fig_models.pdf")


def cv_table(name):
    r = json.load(open(RESULTS / f"{name}.json"))
    return pd.DataFrame([{**c["params"], "cv_mean": c["cv_mean"], "cv_std": c["cv_std"]} for c in r["cv"]])


def fig_tuning():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.9))
    knn = cv_table("cls_knn")
    for metric, col in zip(["euclidean", "manhattan", "cosine"], [BLUE, ORANGE, AQUA]):
        s = knn[knn.metric == metric].sort_values("k")
        axes[0].plot(s.k, s.cv_mean, "-o", ms=2.5, lw=1.2, color=col, label=metric)
    axes[0].set_xscale("log")
    axes[0].set_xticks([5, 15, 25, 50, 100], ["5", "15", "25", "50", "100"])
    axes[0].set(xlabel="k (neighbours)", ylabel="CV accuracy", title="KNN classification")
    axes[0].legend(frameon=False)
    cart = cv_table("cls_cart_tree")
    cart["max_depth"] = cart["max_depth"].fillna(40)
    for leaf, col in zip([1, 5, 20], [BLUE, ORANGE, AQUA]):
        s = cart[(cart.criterion == "gini") & (cart.min_samples_leaf == leaf)].sort_values("max_depth")
        axes[1].plot(s.max_depth, s.cv_mean, "-o", ms=2.5, lw=1.2, color=col, label=f"min leaf {leaf}")
    axes[1].set_xticks([5, 10, 20, 40], ["5", "10", "20", "none"])
    axes[1].set(xlabel="max depth", title="CART tree (Gini)")
    axes[1].legend(frameon=False)
    labels, vals, errs, cols = [], [], [], []
    for name, short in [("cls_id3", "ID3"), ("cls_c45", "C4.5")]:
        t = cv_table(name)
        for prune in [False, True]:
            s = t[(t.prune == prune)].sort_values("cv_mean").iloc[-1]
            labels.append(f"{short}\n{'pruned' if prune else 'unpruned'}")
            vals.append(s.cv_mean)
            errs.append(s.cv_std)
            cols.append(ORANGE if prune else BLUE)
    axes[2].bar(range(4), vals, yerr=errs, color=cols, width=0.6, capsize=1.5, error_kw={"elinewidth": 0.8})
    axes[2].set_xticks(range(4), labels)
    axes[2].set_ylim(min(vals) - 0.02, max(vals) + 0.01)
    axes[2].set(title="ID3 vs C4.5, reduced-error pruning")
    axes[2].grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_tuning.pdf")


def fig_learning_curve():
    lc = pd.read_csv(RESULTS / "learning_curve.csv")
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.7))
    for ax, task, models in [(axes[0], "regression", [("reg_linear_regression", BLUE), ("reg_random_forest", ORANGE)]),
                             (axes[1], "classification", [("cls_logistic_exact", BLUE), ("cls_random_forest", ORANGE), ("cls_naive_bayes", AQUA)])]:
        for name, col in models:
            s = lc[lc.model == name]
            if len(s):
                ax.plot(s.train_rows / 1000, s.test_score, "-o", ms=2.5, lw=1.2, color=col, label=NAMES[name][0].replace(" (exact)", ""))
        ax.set_xscale("log")
        ax.set_xticks([3, 6, 14, 29, 58], ["3k", "6k", "14k", "29k", "58k"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("training rows")
        ax.set_ylabel("test R²" if task == "regression" else "test accuracy")
        ax.legend(frameon=False, fontsize=5.5, loc="lower right")
    axes[0].set_ylim(0.25, 0.45)
    fig.tight_layout()
    fig.savefig(FIG / "fig_learning_curve.pdf")


def fig_confusion():
    """The chosen regression model (predicted salary put through the class edges) against a typical classifier."""
    y = pd.read_csv(ROOT / "data" / "processed" / "test_categorical.csv")["salary_class"].to_numpy()
    edges = np.log([100000, 150000, 200000])
    models = [("reg_random_forest", "Random forest regression\n(predicted salary → class)"), ("cls_logistic_exact", "Logistic regression\n(classifier)")]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.95))
    short = ["Low", "Low-mid", "Up-mid", "High"]
    for ax, (name, title) in zip(axes, models):
        p = np.load(RESULTS / "preds" / f"{name}.npz")["pred"]
        c = np.digitize(p, edges) if name.startswith("reg") else p.astype(int)
        m = np.zeros((4, 4))
        for t, q in zip(y, c):
            m[t, q] += 1
        m = m / m.sum(axis=1, keepdims=True)
        ax.imshow(m, cmap="Blues", vmin=0, vmax=0.8)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=5.5, color="white" if m[i, j] > 0.45 else INK)
        ax.set_xticks(range(4), short, rotation=30, ha="right")
        ax.set_yticks(range(4), short if ax is axes[0] else [])
        ax.set_xlabel("predicted class")
        ax.set_title(title, loc="left", fontsize=6.5)
        ax.grid(False)
    axes[0].set_ylabel("true class")
    fig.tight_layout()
    fig.savefig(FIG / "fig_confusion.pdf")


def fig_mlp_updates():
    f = RESULTS / "mlp_updates.json"
    if not f.exists():
        return
    d = json.load(open(f))
    passes = RESULTS / "network_passes.csv"
    fig, axes = plt.subplots(2 if passes.exists() else 1, 1, figsize=(3.4, 3.7 if passes.exists() else 1.7), squeeze=False)
    ax = axes[0, 0]
    for key, col, lab in [("sgd", BLUE, "stochastic (update per row)"), ("batch", ORANGE, "batch (update per pass)")]:
        ax.plot(np.arange(1, len(d[key]["loss"]) + 1), d[key]["loss"], lw=1.2, color=col, label=lab)
    ax.set_xscale("log")
    ax.set(xlabel="passes over the training data", ylabel="training error ½·mean Σ(t−o)²")
    ax.set_title("(a) training error, seed 42", loc="left")
    ax.legend(frameon=False)
    if passes.exists():
        #(b) test accuracy after every stochastic pass, two seeds, against the spread of the Adam network
        ax = axes[1, 0]
        tr = pd.read_csv(passes)
        for seed, col in [(42, BLUE), (0, YELLOW)]:
            t = tr[tr.seed == seed]
            ax.plot(t["pass"], t.test_accuracy, "-o", ms=2.2, lw=1, color=col, label=f"sigmoid network, seed {seed}")
        ax.set(xlabel="pass", ylabel="test accuracy", xticks=[1, 5, 10, 15, 20])
        ax.set_title("(b) test accuracy after each stochastic pass", loc="left")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2, fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "fig_mlp_updates.pdf")


def main():
    FIG.mkdir(exist_ok=True)
    fig_models()
    fig_tuning()
    fig_learning_curve()
    fig_confusion()
    fig_mlp_updates()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
