"""Job titles the model has never seen (success criterion 7 of Phase III, and the free-text title box of the app).

The titles of the 57,530 training rows are split into 5 groups. Each group is held out once: the model is trained on
the rows of the other titles and scored on the rows of the held-out titles. With one-hot titles an unseen title can
only fall into the "Other" column; with the text embedding it gets its own vector next to similar titles.
Writes results/unseen_titles.csv.  Usage: python src/unseen_titles.py [net] [forest]"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["PYTHONPATH"] = str(Path(__file__).resolve().parent) + os.pathsep + os.environ.get("PYTHONPATH", "")
import data  # noqa: E402
from study import BASE, best_arch  # noqa: E402

SEEDS = (0, 1, 2)


def fold_data(k):
    """Inputs for title group k, re-encoded with the Phase III recipe fitted on the kept titles only."""
    base = data.base()
    dedup = data.p3h.load_dedup()
    raw = dedup.loc[base["train"]["row_id"]].reset_index(drop=True)
    splits = list(GroupKFold(n_splits=5).split(raw, groups=raw["job_title_full"]))
    tr, va = splits[k]
    tr_raw, va_raw = raw.iloc[tr].reset_index(drop=True), raw.iloc[va].reset_index(drop=True)
    oh = data.p3h.encode_frames(tr_raw, va_raw)
    em = data.p3h.encode_frames(tr_raw, va_raw, title_vectors=data.title_vectors())
    n_other = em["Xtr"].shape[1] - 384
    X = {"onehot": (oh["Xtr"], oh["Xte"]), "emb": (em["Xtr"], em["Xte"]),
         "both": (np.hstack([oh["Xtr"], em["Xtr"][:, n_other:]]), np.hstack([oh["Xte"], em["Xte"][:, n_other:]]))}
    return X, oh["ytr_reg"], oh["yte_reg"], va_raw["job_title_full"].nunique(), len(va)


def run(model, variant, k, seed):
    import torch
    torch.set_num_threads(1)
    from net import SalaryNet
    X, ytr, yva, n_titles, n_rows = fold_data(k)
    Xtr, Xva = X[variant]
    t = time.time()
    if model == "network":
        h, a = best_arch()
        m = SalaryNet(**{**BASE, "hidden": h, "activation": a}, seed=seed).fit(Xtr, ytr)
    else:
        from forest import forest
        m = forest(seed=seed, n_jobs=1).fit(Xtr, ytr)
    p = m.predict(Xva)
    return {"model": model, "variant": variant, "group": k, "seed": seed, "held_out_titles": n_titles, "rows": n_rows,
            "fit_seconds": time.time() - t, **data.metrics(yva, p), "sse": float(np.sum((yva - p) ** 2)),
            "sst_about_train_mean": float(np.sum((yva - ytr.mean()) ** 2))}


if __name__ == "__main__":
    which = sys.argv[1:] or ["net", "forest"]
    jobs = []
    if "net" in which:
        jobs += [("network", v, k, s) for v in ("onehot", "emb", "both") for k in range(5) for s in SEEDS]
    if "forest" in which:
        jobs += [("forest", v, k, 42) for v in ("onehot", "emb") for k in range(5)]
    rows = Parallel(n_jobs=int(os.environ.get("N_JOBS", 8)), verbose=1)(delayed(run)(*j) for j in jobs)
    out = data.RESULTS / "unseen_titles.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    new = pd.DataFrame(rows)
    if len(old):
        old = old[~old.model.isin(new.model.unique())]
    df = pd.concat([old, new], ignore_index=True)
    df.to_csv(out, index=False)
    g = df.groupby(["model", "variant"])
    #pooled over the 5 groups: every row is predicted once, by a model that never saw its title
    pooled = 1 - g["sse"].sum() / g["sst_about_train_mean"].sum() * len(SEEDS) ** 0
    print(pd.DataFrame({"r2_mean_of_groups": g["r2"].mean(), "r2_pooled": pooled, "rmse_usd": g["rmse_usd"].mean(),
                        "two_plus_off": g["two_plus_off"].mean(), "fit_seconds": g["fit_seconds"].mean()}).round(4))
    print(df.groupby("group")[["held_out_titles", "rows"]].first())
