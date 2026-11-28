"""Phase IV network study (the experiments asked for in the Phase III feedback).

Every setting is scored with the Phase III protocol: 5-fold cross-validation on the 57,530 training rows with the
same folds, R^2 on log salary. Because a network depends on its random start, every setting is trained with 3 seeds
per fold (15 fits) and the scores are averaged. The test set is not touched here (see final.py).

Stages (python src/study.py <stage>):
  arch      hidden layer sizes x activation functions
  actfair   the three activations again, each with its own learning rate and weight decay
  loss      loss functions (and the dollar target) on the chosen architecture
  training  weight decay, dropout, learning rate, batch size, optimiser
  inputs    title one-hot vs title embedding vs both, embedding scaling, recency weights
Each stage writes results/<stage>_runs.csv (one row per fit) and results/<stage>.csv (one row per setting).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["PYTHONPATH"] = str(Path(__file__).resolve().parent) + os.pathsep + os.environ.get("PYTHONPATH", "")
import data  # noqa: E402

SEEDS = (0, 1, 2)
N_JOBS = int(os.environ.get("N_JOBS", 8))
BASE = dict(hidden=(256, 128), activation="relu", loss="mse", target="log", optimizer="adam", lr=1e-3,
            weight_decay=1e-4, dropout=0.0, batch_size=256)


def fit_one(label, cfg, variant, fold, seed, recency=None):
    import torch
    torch.set_num_threads(1)
    from net import SalaryNet
    d = data.variant(variant)
    tr, va = d["folds"] != fold, d["folds"] == fold
    w = None
    if recency:
        #rows of the newest year count `recency` times as much as the others
        w = np.where(d["year_tr"][tr] == d["year_tr"].max(), recency, 1.0)
    t = time.time()
    m = SalaryNet(**cfg, seed=seed).fit(d["Xtr"][tr], d["ytr"][tr], sample_weight=w)
    fit_s = time.time() - t
    p = m.predict(d["Xtr"][va])
    row = {"label": label, "variant": variant, "fold": fold, "seed": seed, "epochs": m.epochs_, "params": m.n_params_,
           "fit_seconds": fit_s, **data.metrics(d["ytr"][va], p)}
    newest = d["year_tr"][va] == d["year_tr"].max()
    row["r2_newest_year"] = data.metrics(d["ytr"][va][newest], p[newest])["r2"]
    return row


def run_stage(stage, settings):
    """settings: list of (label, cfg, variant, recency). Runs 5 folds x SEEDS for each and saves both tables."""
    jobs = [(lab, cfg, var, f, s, rec) for lab, cfg, var, rec in settings for f in range(5) for s in SEEDS]
    print(f"{stage}: {len(settings)} settings, {len(jobs)} fits", flush=True)
    t = time.time()
    rows = Parallel(n_jobs=N_JOBS, verbose=1)(delayed(fit_one)(*j) for j in jobs)
    runs = pd.DataFrame(rows)
    data.RESULTS.mkdir(exist_ok=True)
    runs.to_csv(data.RESULTS / f"{stage}_runs.csv", index=False)
    summary = summarise(runs, settings)
    summary.to_csv(data.RESULTS / f"{stage}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.max_colwidth", 60):
        print(summary.drop(columns=["config"]).round(4).to_string(index=False))
    print(f"{stage} took {time.time() - t:.0f}s", flush=True)
    return summary


def summarise(runs, settings):
    out = []
    for lab, cfg, var, rec in settings:
        r = runs[runs.label == lab]
        by_fold = r.groupby("fold")["r2"].mean()                 # mean over seeds, per fold
        by_seed = r.groupby("seed")["r2"].mean()                 # 5-fold CV score of each seed
        out.append({"label": lab, "variant": var, "cv_r2": by_fold.mean(), "fold_sd": by_fold.std(ddof=0),
                    "seed_sd": by_seed.std(ddof=0), "fold_min": by_fold.min(), "fold_max": by_fold.max(),
                    **{f"fold{k}": by_fold[k] for k in range(5)},
                    "rmse_usd": r.rmse_usd.mean(), "mae_usd": r.mae_usd.mean(), "two_plus_off": r.two_plus_off.mean(),
                    "upper_middle_recall": r.upper_middle_recall.mean(), "r2_newest_year": r.r2_newest_year.mean(),
                    "epochs": r.epochs.mean(), "params": int(r.params.iloc[0]), "fit_seconds": r.fit_seconds.mean(),
                    "config": json.dumps({**cfg, "recency": rec}, default=list)})
    return pd.DataFrame(out)


def name(hidden):
    return "+".join(str(h) for h in hidden)


def best_arch():
    """Architecture chosen in the `arch` stage: best CV score; a smaller network within 0.001 of it wins (Occam)."""
    a = pd.read_csv(data.RESULTS / "arch.csv")
    top = a.cv_r2.max()
    pick = a[a.cv_r2 >= top - 0.001].sort_values("params").iloc[0]
    cfg = json.loads(pick.config)
    return tuple(cfg["hidden"]), cfg["activation"]


def stage_arch():
    sizes = [(16,), (64,), (256,), (64, 32), (128, 64), (256, 128), (512, 256), (256, 128, 64), (512, 256, 128)]
    settings = [(f"{name(h)} {a}", {**BASE, "hidden": h, "activation": a}, "onehot", None)
                for a in ("sigmoid", "tanh", "relu") for h in sizes]
    #a network with no non-linearity is a linear model: the check that the code agrees with linear regression (0.398)
    settings.append(("64 identity", {**BASE, "hidden": (64,), "activation": "identity"}, "onehot", None))
    return run_stage("arch", settings)


def stage_actfair():
    """Second look at the activations: each one with its own learning rate and weight decay, and more patience,
    so that a poor score is not just a poor setting."""
    settings = [(f"{name(h)} {a}, lr {lr:g}, decay {wd:g}", {**BASE, "hidden": h, "activation": a, "lr": lr, "weight_decay": wd, "patience": 20},
                 "onehot", None)
                for a in ("sigmoid", "tanh", "relu") for h in ((256,), (256, 128)) for lr in (1e-3, 3e-3) for wd in (0.0, 1e-4)]
    return run_stage("actfair", settings)


def stage_arch2():
    """The size sweep again for sigmoid and tanh with the settings that suit them (found in `actfair`): weight decay
    off, and learning rate 0.003 for sigmoid. The figure uses these, so every activation is shown at its best."""
    sizes = [(16,), (64,), (256,), (64, 32), (128, 64), (256, 128), (512, 256), (256, 128, 64), (512, 256, 128)]
    own = {"sigmoid": {"lr": 3e-3, "weight_decay": 0.0, "patience": 20}, "tanh": {"lr": 1e-3, "weight_decay": 0.0, "patience": 20}}
    settings = [(f"{name(h)} {a}", {**BASE, "hidden": h, "activation": a, **own[a]}, "onehot", None)
                for a in ("sigmoid", "tanh") for h in sizes]
    return run_stage("arch2", settings)


def stage_loss():
    h, a = best_arch()
    b = {**BASE, "hidden": h, "activation": a}
    settings = [("squared error, log salary", b, "onehot", None),
                ("absolute error, log salary", {**b, "loss": "mae"}, "onehot", None),
                ("Huber (delta 1), log salary", {**b, "loss": "huber", "huber_delta": 1.0}, "onehot", None),
                ("Huber (delta 0.5), log salary", {**b, "loss": "huber", "huber_delta": 0.5}, "onehot", None),
                ("squared error, dollars", {**b, "target": "usd"}, "onehot", None),
                ("absolute error, dollars", {**b, "target": "usd", "loss": "mae"}, "onehot", None)]
    return run_stage("loss", settings)


def stage_training():
    h, a = best_arch()
    b = {**BASE, "hidden": h, "activation": a}
    settings = [("baseline (Adam, lr 0.001, batch 256, decay 1e-4)", b, "onehot", None)]
    settings += [(f"weight decay {v:g}", {**b, "weight_decay": v}, "onehot", None) for v in (0.0, 1e-5, 1e-3, 1e-2)]
    settings += [(f"dropout {v:g}", {**b, "dropout": v}, "onehot", None) for v in (0.1, 0.3, 0.5)]
    settings += [(f"learning rate {v:g}", {**b, "lr": v}, "onehot", None) for v in (3e-4, 3e-3)]
    settings += [(f"batch size {v}", {**b, "batch_size": v}, "onehot", None) for v in (64, 1024)]
    settings += [("SGD with momentum, lr 0.01", {**b, "optimizer": "sgd_momentum", "lr": 0.01}, "onehot", None),
                 ("plain SGD, lr 0.05", {**b, "optimizer": "sgd", "lr": 0.05}, "onehot", None)]
    return run_stage("training", settings)


def stage_inputs2():
    """Embedding inputs once more: the standardised embedding (custom scaling of that feature block), and the
    hidden-layer size and dropout re-checked on the embedding inputs, since the first sweeps used one-hot titles."""
    h, a = best_arch()
    b = {**BASE, "hidden": h, "activation": a}
    settings = [("title embedding, standardised (427)", b, "emb_z", None),
                ("one-hot + embedding, standardised (559)", b, "both_z", None)]
    for hid in ((64,), (256,), (256, 128), (512, 256)):
        for dr in (0.0, 0.3):
            settings.append((f"embedding, {name(hid)} units, dropout {dr:g}", {**b, "hidden": hid, "dropout": dr}, "emb", None))
    return run_stage("inputs2", settings)


def stage_inputs():
    h, a = best_arch()
    b = {**BASE, "hidden": h, "activation": a}
    settings = [("title one-hot (175 columns)", b, "onehot", None),
                ("title embedding (427)", b, "emb", None),
                ("title embedding, standardised (427)", b, "emb_z", None),
                ("one-hot + embedding (559)", b, "both", None),
                ("one-hot + embedding, standardised (559)", b, "both_z", None),
                ("one-hot, newest year weighted x2", b, "onehot", 2.0),
                ("one-hot, newest year weighted x4", b, "onehot", 4.0)]
    return run_stage("inputs", settings)


if __name__ == "__main__":
    {"arch": stage_arch, "actfair": stage_actfair, "arch2": stage_arch2, "inputs2": stage_inputs2, "loss": stage_loss, "training": stage_training, "inputs": stage_inputs}[sys.argv[1]]()
