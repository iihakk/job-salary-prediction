"""Joint grid search for the network (asked for in the Phase IV feedback).

Phase IV changed one setting at a time. Here five settings are searched together: every combination of
activation x hidden layers x learning rate x weight decay x dropout is trained and scored with the same protocol as
before (5-fold cross-validation on the 57,530 training rows, same folds, R^2 on log salary, title embedding inputs).
Stage 1 scores all combinations with one seed per fold. Stage 2 trains the best eight and the Phase IV design
with five seeds per fold and scores them as single networks and as the 5-network average, which is what is deployed.
The test set is not used here.

  python model/grid_search.py grid       # stage 1  -> results/grid_runs.csv, results/grid.csv
  python model/grid_search.py confirm    # stage 2  -> results/grid_confirm.csv, results/grid_choice.json, model/config.json
  python model/grid_search.py choose     # the decision again from the two result tables (no training)
"""
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
from functools import lru_cache  # noqa: E402

from salary import features as F  # noqa: E402   (the same preprocessing the service uses)


@lru_cache(maxsize=1)
def training_data():
    """The 57,530 training rows as the 427-column matrix, the log salaries and the Phase III fold of every row."""
    from salary.embed import Embedder
    rows = F.load_rows("train")
    spec = F.build_spec(rows)
    return {"Xtr": F.matrix(rows, spec, Embedder()), "ytr": np.log(rows["salary_in_usd"].to_numpy(float)), "folds": rows["fold"].to_numpy()}

RESULTS = ROOT / "results"
N_JOBS = int(os.environ.get("N_JOBS", 7))
FIXED = dict(loss="mse", target="log", optimizer="adam", batch_size=256)
GRID = {"activation": ["relu", "tanh"],
        "hidden": [(64,), (128,), (256,), (512,), (256, 128)],
        "lr": [0.0005, 0.001, 0.003],
        "weight_decay": [0.0, 1e-5, 1e-4, 1e-3],
        "dropout": [0.0, 0.15, 0.3]}
PHASE4 = dict(activation="relu", hidden=(256,), lr=0.001, weight_decay=1e-4, dropout=0.0)


def label(c):
    return f"{c['activation']}|{'-'.join(str(h) for h in c['hidden'])}|lr{c['lr']}|wd{c['weight_decay']}|do{c['dropout']}"


def fit_one(cfg, fold, seed):
    import torch
    torch.set_num_threads(1)
    from salary.net import SalaryNet
    d = training_data()
    tr, va = d["folds"] != fold, d["folds"] == fold
    t = time.time()
    m = SalaryNet(**FIXED, **cfg, seed=seed).fit(d["Xtr"][tr], d["ytr"][tr])
    p = m.predict(d["Xtr"][va])
    return {"label": label(cfg), **{k: (str(v) if k == "hidden" else v) for k, v in cfg.items()}, "fold": fold, "seed": seed,
            "epochs": m.epochs_, "params": m.n_params_, "fit_seconds": time.time() - t, **F.metrics(d["ytr"][va], p)}, p


def stage_grid():
    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    jobs = [(c, f, 0) for c in combos for f in range(5)]
    print(f"grid: {len(combos)} combinations, {len(jobs)} fits, {N_JOBS} workers", flush=True)
    t, rows = time.time(), []
    out = RESULTS / "grid_runs.csv"
    for i, (row, _) in enumerate(Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(delayed(fit_one)(*j) for j in jobs)):
        rows.append(row)
        if (i + 1) % 100 == 0 or i + 1 == len(jobs):
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"  {i + 1}/{len(jobs)} fits, {time.time() - t:.0f}s", flush=True)
    runs = pd.DataFrame(rows)
    g = runs.groupby("label")
    summary = g.agg(activation=("activation", "first"), hidden=("hidden", "first"), lr=("lr", "first"),
                    weight_decay=("weight_decay", "first"), dropout=("dropout", "first"), cv_r2=("r2", "mean"),
                    fold_min=("r2", "min"), fold_max=("r2", "max"), rmse_usd=("rmse_usd", "mean"), mae_usd=("mae_usd", "mean"),
                    epochs=("epochs", "mean"), params=("params", "first"), fit_seconds=("fit_seconds", "mean"), folds=("fold", "count"))
    summary = summary.sort_values("cv_r2", ascending=False).reset_index()
    summary.to_csv(RESULTS / "grid.csv", index=False)
    with pd.option_context("display.width", 220):
        print(summary.head(15).round(4).to_string(index=False))
        print("Phase IV design in the grid:")
        print(summary[summary.label == label(PHASE4)].round(4).to_string(index=False))
    print(f"grid took {time.time() - t:.0f}s", flush=True)


def stage_confirm(top=8):
    """Five random starts per fold for the best grid combinations and the Phase IV design: single networks and their average."""
    grid = pd.read_csv(RESULTS / "grid.csv")
    combos = []
    for _, r in grid.head(top).iterrows():
        combos.append(dict(activation=r.activation, hidden=tuple(int(x) for x in r.hidden.strip("()").split(",") if x.strip()),
                           lr=float(r.lr), weight_decay=float(r.weight_decay), dropout=float(r.dropout)))
    if label(PHASE4) not in [label(c) for c in combos]:
        combos.append(PHASE4)
    seeds = (0, 1, 2, 3, 4)
    jobs = [(c, f, s) for c in combos for f in range(5) for s in seeds]
    print(f"confirm: {len(combos)} combinations, {len(jobs)} fits", flush=True)
    t = time.time()
    res = Parallel(n_jobs=N_JOBS)(delayed(fit_one)(*j) for j in jobs)
    d = training_data()
    rows = []
    for c in combos:
        mine = [(row, p) for (row, p), j in zip(res, jobs) if label(j[0]) == label(c)]
        single = np.mean([row["r2"] for row, _ in mine if row["seed"] in (0, 1, 2)])        # as in Phase IV: 3 seeds x 5 folds
        ens, ens_usd = [], []
        for f in range(5):
            va = d["folds"] == f
            p = np.mean([p for row, p in mine if row["fold"] == f], axis=0)                  # average of the 5 networks
            m = F.metrics(d["ytr"][va], p)
            ens.append(m["r2"]); ens_usd.append(m["rmse_usd"])
        rows.append({"label": label(c), **{k: (str(v) if k == "hidden" else v) for k, v in c.items()},
                     "single_cv_r2": single, "ensemble_cv_r2": float(np.mean(ens)), "ensemble_folds": [round(x, 4) for x in ens],
                     "ensemble_rmse_usd": float(np.mean(ens_usd)), "fit_seconds": float(np.mean([row["fit_seconds"] for row, _ in mine])),
                     "params": mine[0][0]["params"], "is_phase4": label(c) == label(PHASE4)})
    out = pd.DataFrame(rows).sort_values("ensemble_cv_r2", ascending=False)
    out.to_csv(RESULTS / "grid_confirm.csv", index=False)
    choose()


def summarise_grid():
    """results/grid.csv from the fits saved so far (combinations with all 5 folds)."""
    runs = pd.read_csv(RESULTS / "grid_runs.csv")
    g = runs.groupby("label")
    summary = g.agg(activation=("activation", "first"), hidden=("hidden", "first"), lr=("lr", "first"),
                    weight_decay=("weight_decay", "first"), dropout=("dropout", "first"), cv_r2=("r2", "mean"),
                    fold_min=("r2", "min"), fold_max=("r2", "max"), rmse_usd=("rmse_usd", "mean"), mae_usd=("mae_usd", "mean"),
                    epochs=("epochs", "mean"), params=("params", "first"), fit_seconds=("fit_seconds", "mean"), folds=("fold", "count"))
    summary = summary[summary.folds == 5].sort_values("cv_r2", ascending=False).reset_index()
    summary.to_csv(RESULTS / "grid.csv", index=False)
    return summary


def choose():
    """The decision, from results/grid.csv and results/grid_confirm.csv."""
    import ast
    grid = pd.read_csv(RESULTS / "grid.csv")
    out = pd.read_csv(RESULTS / "grid_confirm.csv")
    out["ensemble_folds"] = out["ensemble_folds"].map(ast.literal_eval)
    parse = lambda r: dict(activation=r.activation, hidden=tuple(ast.literal_eval(r.hidden)), lr=float(r.lr), weight_decay=float(r.weight_decay), dropout=float(r.dropout))
    combos = [parse(r) for _, r in out.iterrows()]
    n_fits_confirm = len(out) * 25
    #the choice: the best confirmed combination replaces the Phase IV design only if its 5-network average is better
    #by more than the seed-to-seed spread of that score (0.001, Phase IV)
    best, p4 = out.iloc[0], out[out.is_phase4].iloc[0]
    wins = int(sum(a > b for a, b in zip(best.ensemble_folds, p4.ensemble_folds)))
    adopt = bool((not best.is_phase4) and best.ensemble_cv_r2 - p4.ensemble_cv_r2 > 0.001)
    chosen = next(c for c in combos if label(c) == (best.label if adopt else p4.label))
    grid_rank = int(grid.index[grid.label == label(PHASE4)][0]) + 1
    choice = {"best_label": grid.iloc[0].label, "phase4_label": label(PHASE4), "phase4_grid_rank": grid_rank,
              "phase4_grid_cv": float(grid[grid.label == label(PHASE4)].cv_r2.iloc[0]), "best_grid_cv": float(grid.iloc[0].cv_r2),
              "confirmed_best_label": best.label, "confirmed_best_ensemble": float(best.ensemble_cv_r2), "confirmed_best_single": float(best.single_cv_r2),
              "phase4_ensemble": float(p4.ensemble_cv_r2), "phase4_single": float(p4.single_cv_r2), "folds_won_by_best": wins,
              "adopted": adopt, "chosen": {**chosen, "hidden": list(chosen["hidden"])}, "n_combinations": int(len(grid)),
              "n_fits_grid": int(len(grid) * 5), "n_fits_confirm": n_fits_confirm, "min_gain": 0.001}
    json.dump(choice, open(RESULTS / "grid_choice.json", "w"), indent=1)
    if adopt:
        cfg = json.load(open(ROOT / "model" / "config.json"))
        cfg.update({"hidden": list(chosen["hidden"]), "activation": chosen["activation"], "lr": chosen["lr"],
                    "weight_decay": chosen["weight_decay"], "dropout": chosen["dropout"]})
        json.dump(cfg, open(ROOT / "model" / "config.json", "w"), indent=1)
    print(json.dumps(choice, indent=1))
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        print(out.drop(columns=["ensemble_folds"]).round(4).to_string(index=False))



if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    {"grid": stage_grid, "confirm": stage_confirm, "summarise": summarise_grid, "choose": choose}[sys.argv[1]]()
