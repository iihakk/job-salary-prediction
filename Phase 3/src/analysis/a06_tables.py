"""LaTeX tables for the report (tables/*.tex), generated from the results files so that no number is
copied by hand."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from a01_summary import BEYOND, NAMES  # noqa: E402
from common import CLASS_NAMES, RESULTS, ROOT  # noqa: E402

TABLES = ROOT / "tables"
PARAM_NAMES = {"k": "k", "metric": "", "max_depth": "depth", "min_samples_leaf": "leaf", "n_estimators": "trees",
               "max_features": "m", "depth": "depth", "learning_rate": "lr", "hidden": "hidden", "lr": "lr",
               "C": "C", "gamma": r"$\gamma$", "epsilon": r"$\epsilon$", "degree": "degree", "eta0": r"$\eta$",
               "epochs": "passes", "alpha": r"$\alpha$", "criterion": "", "structure": "", "prune": "",
               "min_samples_split": "min split", "fit_intercept": "intercept"}


def fmt_params(p):
    parts = []
    for k, v in p.items():
        if k == "prune":
            parts.append("pruned" if v else "unpruned")
            continue
        if k == "fit_intercept":
            parts.append("no intercept" if not v else "intercept")
            continue
        if isinstance(v, list):
            v = "-".join(map(str, v))
        if v is None:
            v = "none"
        if k == "structure":
            v = str(v).split("_")[0]
        name = PARAM_NAMES.get(k, k)
        parts.append(f"{name}={v}" if name else str(v))
    return ", ".join(parts) if parts else "none"


def num(v, d=3):
    #avoid printing -0.000
    return f"{0.0 if abs(v) < 0.5 * 10 ** -d else v:.{d}f}"


def pm(m, s, d=3):
    return f"{num(m, d)} $\\pm$ {num(s, d)}"


def esc(s):
    return s.replace("&", r"\&").replace("_", r"\_")


def write(name, body):
    TABLES.mkdir(exist_ok=True)
    (TABLES / name).write_text(body)


def results():
    out = {}
    for f in RESULTS.glob("*.json"):
        r = json.load(open(f))
        #the beyond-course networks are left out of the report tables
        if "task" in r and r["name"] in NAMES and r["name"] not in BEYOND:
            out[r["name"]] = r
    return out


def main_tables(R):
    for task in ["regression", "classification"]:
        rows = sorted([r for r in R.values() if r["task"] == task], key=lambda r: -r["cv_best_mean"])
        lines = []
        for r in rows:
            t = r["test"]
            sub = r"$^\dagger$" if r["cv_rows"] < 20000 else ""
            fit = f"{r['fit_seconds']:.0f}" if r["fit_seconds"] >= 1 else f"{r['fit_seconds']:.1f}"
            if task == "regression":
                lines.append(f"{esc(NAMES[r['name']][0])}{sub} & {esc(fmt_params(r['best_params']))} & {pm(r['cv_best_mean'], r['cv_best_std'])} & "
                             f"{num(t['r2'])} & {t['rmse_usd'] / 1000:.1f} & {t['binned_accuracy']:.3f} & {fit} \\\\")
            else:
                auc = f"{t['macro_auc']:.3f}" if t.get("macro_auc") is not None else "n/a"
                lines.append(f"{esc(NAMES[r['name']][0])}{sub} & {esc(fmt_params(r['best_params']))} & {pm(r['cv_best_mean'], r['cv_best_std'])} & "
                             f"{t['accuracy']:.3f} & {t['macro_f1']:.3f} & {t['per_class']['Upper-middle']['recall']:.3f} & {t['within_one']:.3f} & {auc} & {fit} \\\\")
        if task == "regression":
            head = (r"\begin{tabular}{@{}llrrrrr@{}}" "\n" r"\toprule" "\n"
                    r"Model & Chosen setting & CV $R^2$ & Test $R^2$ & RMSE (k\$) & Binned acc. & Fit (s) \\" "\n" r"\midrule")
        else:
            head = (r"\begin{tabular}{@{}llrrrrrrr@{}}" "\n" r"\toprule" "\n"
                    r"Model & Chosen setting & CV accuracy & Test acc. & Macro F1 & Upper-mid recall & Within one & AUC & Fit (s) \\" "\n" r"\midrule")
        write(f"tab_{task}.tex", head + "\n" + "\n".join(lines) + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")


def grid_table(R):
    lines = []
    for name in sorted(R, key=lambda n: (R[n]["task"], NAMES[n][0])):
        r = R[name]
        if not r["grid"]:
            continue
        g = "; ".join(f"{PARAM_NAMES.get(k, k) or k} $\\in$ \\{{{', '.join(esc('-'.join(map(str, v)) if isinstance(v, list) else ('none' if v is None else str(v))) for v in vals)}\\}}"
                      for k, vals in r["grid"].items())
        task = "R" if r["task"] == "regression" else "C"
        lines.append(f"{esc(NAMES[name][0])} ({task}) & {g} & {len(r['cv'])} \\\\")
    write("tab_grids.tex", r"\begin{tabular}{@{}p{0.27\linewidth}p{0.6\linewidth}r@{}}" "\n" r"\toprule" "\n"
          r"Model (task) & Values tried & Settings \\" "\n" r"\midrule" "\n" + "\n".join(lines) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")


def per_class_table(R, top):
    lines = []
    for name in top["classification"]:
        pc = R[name]["test"]["per_class"]
        cells = " & ".join(f"{pc[c]['precision']:.2f} / {pc[c]['recall']:.2f} / {pc[c]['f1']:.2f} / {pc[c]['accuracy']:.2f}" for c in CLASS_NAMES)
        lines.append(f"{esc(NAMES[name][0])} & {cells} \\\\")
    write("tab_per_class.tex", r"\begin{tabular}{@{}lrrrr@{}}" "\n" r"\toprule" "\n"
          r"Model & Low & Lower-middle & Upper-middle & High \\" "\n" r"\midrule" "\n" + "\n".join(lines) + "\n"
          r"\bottomrule" "\n" r"\end{tabular}" "\n")


def top3_table(R, top):
    a = json.load(open(RESULTS / "top3_analysis.json"))
    runs = pd.DataFrame(a["runs"])
    lines = []
    for task in ["regression"]:
        for name in top[task]:
            r = R[name]
            folds = r["cv_best_folds"]
            sub = runs[runs.name == name]
            seeds = sub[sub.key == "seeds"]["score"]
            seed_txt = f"{seeds.min():.3f} / {seeds.max():.3f}" if len(seeds) else "deterministic"
            def get(k):
                s = sub[sub.key == k]["score"]
                return f"{s.iloc[0]:.3f}" if len(s) else "n/a"
            test = r["test"]["r2"] if task == "regression" else r["test"]["accuracy"]
            lines.append(f"{esc(NAMES[name][0])} & {min(folds):.3f} / {max(folds):.3f} & {test:.3f} & {seed_txt} & "
                         f"{get('drift')} & {get('merged')} & {get('emb')} & {get('cluster20')} \\\\")
    write("tab_top3.tex", r"\begin{tabular}{@{}lrrrrrrr@{}}" "\n" r"\toprule" "\n"
          r"Model & Worst / best fold & Test & 5 seeds (worst / best) & 2024$\to$2025 & Pairs merged & Title embedding & 20 title clusters \\" "\n"
          r"\midrule" "\n" + "\n".join(lines) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")

EXPLAIN = {"reg_random_forest": "importances", "reg_svr_rbf": "no", "reg_bagging_trees": "importances"}
SHORT = {"reg_random_forest": "Random forest", "reg_svr_rbf": "RBF SVR", "reg_bagging_trees": "Bagged trees"}


def choice_table(R, top):
    """The three regression candidates against the success criteria of Section 2.4."""
    a = pd.DataFrame(json.load(open(RESULTS / "top3_analysis.json"))["runs"])
    serv = {d["name"]: d for d in json.load(open(RESULTS / "serving.json"))["serving"]}
    names = top["regression"]
    def run(name, key):
        sub = a[(a.name == name) & (a.key == key)]["score"]
        return sub
    rows = [("CV $R^2$", [pm(R[n]["cv_best_mean"], R[n]["cv_best_std"]) for n in names]),
            ("Test $R^2$ (our seed)", [num(R[n]["test"]["r2"]) for n in names]),
            ("Test $R^2$, 5 seeds", [f"{run(n, 'seeds').min():.3f} / {run(n, 'seeds').max():.3f}" if len(run(n, "seeds")) else "fixed" for n in names]),
            ("RMSE (k\\$)", [f"{R[n]['test']['rmse_usd'] / 1000:.1f}" for n in names]),
            ("Class within one", [f"{R[n]['test']['binned_within_one']:.3f}" for n in names]),
            ("Test on 2025", [f"{run(n, 'drift').iloc[0]:.3f}" for n in names]),
            ("With title embedding", [f"{run(n, 'emb').iloc[0]:.3f}" for n in names]),
            ("Full refit (s)", [f"{R[n]['fit_seconds']:.1f}" for n in names]),
            ("Predict one row (ms)", [f"{serv[n]['latency_ms']:.2f}" for n in names]),
            ("Model size (MB)", [f"{serv[n]['size_mb']:.1f}" for n in names]),
            ("Explanation", [EXPLAIN[n] for n in names])]
    head = " & ".join(SHORT[n] for n in names)
    lines = [f"{k} & " + " & ".join(v) + " \\\\" for k, v in rows]
    write("tab_choice.tex", r"\begin{tabular}{@{}lrrr@{}}" "\n" r"\toprule" "\n" f"Criterion & {head} \\\\" "\n" r"\midrule" "\n"
          + "\n".join(lines) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")


def main():
    R = results()
    top = json.load(open(RESULTS / "top3.json"))
    main_tables(R)
    grid_table(R)
    per_class_table(R, top)
    if (RESULTS / "top3_analysis.json").exists():
        top3_table(R, top)
    if (RESULTS / "serving.json").exists():
        choice_table(R, top)
    print("tables written:", sorted(p.name for p in TABLES.glob("*.tex")))


if __name__ == "__main__":
    main()
