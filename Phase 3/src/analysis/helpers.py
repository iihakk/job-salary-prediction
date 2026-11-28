"""Helpers for the analysis scripts: re-encode other train / test splits with the exact Phase III recipe
(category lists and work_year min-max fitted on the training part only), refit a saved model setting,
and score it."""
import copy
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import prep  # noqa: E402
from common import CAT_COLS, PROCESSED, RESULTS, SEED, load_data  # noqa: E402

EMB = Path(__file__).resolve().parent.parent.parent / "data/raw/job_title_embeddings.csv"


def load_dedup():
    df = pd.read_csv(PROCESSED / "dedup_all.csv", keep_default_na=False, dtype={"remote_ratio": str})
    df["job_title_full"] = df["job_title"]
    return df


def encode_frames(train_raw, test_raw, title_vectors=None):
    """Same encoding as prep.py, fitted on train_raw. title_vectors: optional {title: vector} that replaces
    the one-hot job_title columns (the categorical codes keep the title groups)."""
    cats = prep.fit_categories(train_raw)
    gtr, gte = prep.group_rare(train_raw, cats), prep.group_rare(test_raw, cats)
    ymin, ymax = int(train_raw.work_year.min()), int(train_raw.work_year.max())
    Xtr, Xte = prep.one_hot(gtr, cats, ymin, ymax), prep.one_hot(gte, cats, ymin, ymax)
    if title_vectors is not None:
        drop = [c for c in Xtr.columns if c.startswith("job_title__")]
        emb_tr = np.vstack([title_vectors[t] for t in train_raw["job_title_full"]])
        emb_te = np.vstack([title_vectors[t] for t in test_raw["job_title_full"]])
        Xtr = np.hstack([Xtr.drop(columns=drop).to_numpy(np.float32), emb_tr.astype(np.float32)])
        Xte = np.hstack([Xte.drop(columns=drop).to_numpy(np.float32), emb_te.astype(np.float32)])
    else:
        Xtr, Xte = Xtr.to_numpy(np.float32), Xte.to_numpy(np.float32)
    codes_tr, codes_te, levels = [], [], {}
    for c in CAT_COLS:
        lv = sorted(set(gtr[c].astype(str)) | set(gte[c].astype(str)))
        levels[c] = lv
        codes_tr.append(pd.Categorical(gtr[c].astype(str), categories=lv).codes)
        codes_te.append(pd.Categorical(gte[c].astype(str), categories=lv).codes)
    folds = np.zeros(len(train_raw), dtype=int)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(train_raw, train_raw["salary_class"])):
        folds[va] = k
    return {"Xtr": Xtr, "Xte": Xte, "Ctr": np.column_stack(codes_tr), "Cte": np.column_stack(codes_te), "levels": levels,
            "ytr_reg": train_raw["log_salary"].to_numpy(), "yte_reg": test_raw["log_salary"].to_numpy(),
            "ytr_cls": train_raw["salary_class"].to_numpy(), "yte_cls": test_raw["salary_class"].to_numpy(),
            "folds": folds}


def title_embeddings():
    emb = pd.read_csv(EMB, index_col="job_title", keep_default_na=False)
    return {t: emb.loc[t].to_numpy() for t in emb.index}


def load_proto(name):
    return joblib.load(RESULTS / "models" / f"{name}.pkl")


def with_seed(model, seed):
    m = copy.deepcopy(model)
    if hasattr(m, "get_params"):
        #also reaches nested ones, e.g. the network inside TransformedTargetRegressor
        keys = [k for k in m.get_params() if k == "random_state" or k.endswith("__random_state")]
        if keys:
            m.set_params(**{k: seed for k in keys})
    if hasattr(m, "seed"):
        m.seed = seed
    return m


def fit_score(model, data, task, features):
    Xtr, Xte = (data["Xtr"], data["Xte"]) if features == "onehot" else (data["Ctr"], data["Cte"])
    ytr = data["ytr_reg"] if task == "regression" else data["ytr_cls"]
    yte = data["yte_reg"] if task == "regression" else data["yte_cls"]
    m = copy.deepcopy(model)
    if hasattr(m, "cards") and m.cards is not None:
        m.cards = [len(data["levels"][c]) for c in CAT_COLS]
    if hasattr(m, "min_categories") and m.min_categories is not None:
        m.min_categories = [len(data["levels"][c]) for c in CAT_COLS]
    m.fit(Xtr, ytr)
    p = m.predict(Xte)
    return (r2_score(yte, p) if task == "regression" else accuracy_score(yte, p)), p


__all__ = ["load_data", "load_dedup", "encode_frames", "title_embeddings", "load_proto", "with_seed", "fit_score"]
