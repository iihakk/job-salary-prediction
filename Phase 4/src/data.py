"""Phase IV data access. Nothing is re-split: the rows, the 80/20 split and the 5 CV folds are the Phase III ones
(read from ../Phase 3/data/processed), so every new score can be compared with the Phase III scores directly.

Input variants ("job title" is the only feature that changes):
  onehot      the 175 one-hot columns of Phase III (132 of them are job titles)
  emb         the 132 title columns replaced by the 384-value text embedding of the title -> 427 columns
  emb_z       same, with every embedding value standardised (mean 0, sd 1 over the training rows)
  both        one-hot titles and the embedding together -> 559 columns
  both_z      same, embedding standardised
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PHASE3 = ROOT.parent / "Phase 3"
RESULTS = ROOT / "results"
sys.path.insert(0, str(PHASE3 / "src"))
sys.path.insert(0, str(PHASE3 / "src" / "analysis"))
import common as p3            # noqa: E402  (Phase III loader and metrics)
import helpers as p3h          # noqa: E402  (Phase III re-encoding helpers and the title embeddings)

CLASS_EDGES = np.asarray(p3.CLASS_EDGES, dtype=float)


@lru_cache(maxsize=1)
def base():
    return p3.load_data()


@lru_cache(maxsize=1)
def title_vectors():
    return p3h.title_embeddings()


@lru_cache(maxsize=None)
def variant(name):
    """Train / test inputs for one variant, plus targets, folds and the year of every row."""
    d = base()
    cols = d["feature_names"]
    is_title = np.array([c.startswith("job_title__") for c in cols])
    Xtr, Xte = d["Xtr"], d["Xte"]
    if name != "onehot":
        vec = title_vectors()
        Etr = np.vstack([vec[t] for t in d["train"]["job_title_full"]]).astype(np.float32)
        Ete = np.vstack([vec[t] for t in d["test"]["job_title_full"]]).astype(np.float32)
        if name.endswith("_z"):
            mu, sd = Etr.mean(0), Etr.std(0)
            sd[sd == 0] = 1.0          #three embedding values are the same for every title
            Etr, Ete = (Etr - mu) / sd, (Ete - mu) / sd
        if name.startswith("emb"):
            Xtr, Xte = np.hstack([Xtr[:, ~is_title], Etr]), np.hstack([Xte[:, ~is_title], Ete])
        elif name.startswith("both"):
            Xtr, Xte = np.hstack([Xtr, Etr]), np.hstack([Xte, Ete])
        else:
            raise ValueError(name)
    return {"Xtr": np.ascontiguousarray(Xtr, dtype=np.float32), "Xte": np.ascontiguousarray(Xte, dtype=np.float32),
            "ytr": d["ytr_reg"], "yte": d["yte_reg"], "folds": d["folds"],
            "year_tr": d["train"]["work_year"].to_numpy(), "year_te": d["test"]["work_year"].to_numpy(),
            "pair_tr": d["train"]["pair_id"].to_numpy(), "pair_te": d["test"]["pair_id"].to_numpy()}


def to_class(usd):
    return np.searchsorted(CLASS_EDGES, np.asarray(usd, dtype=float), side="right")


def true_class(y_log):
    """Class of a true salary given as log salary. The dollars are rounded first: exp(log(150000)) comes out a
    hair under 150000 and would otherwise land one class too low."""
    return to_class(np.round(np.exp(np.asarray(y_log, dtype=float))))


def metrics(y_log, p_log):
    """Same regression metrics as Phase III, plus the mean absolute error in dollars and the share of rows
    whose predicted class is two or more classes away from the true one."""
    y_log, p_log = np.asarray(y_log, dtype=float), np.asarray(p_log, dtype=float)
    usd, p_usd = np.exp(y_log), np.exp(p_log)
    c, cp = true_class(y_log), to_class(p_usd)
    ss_res, ss_tot = np.sum((y_log - p_log) ** 2), np.sum((y_log - y_log.mean()) ** 2)
    return {"r2": float(1 - ss_res / ss_tot), "rmse_log": float(np.sqrt(np.mean((y_log - p_log) ** 2))),
            "rmse_usd": float(np.sqrt(np.mean((usd - p_usd) ** 2))), "mae_usd": float(np.mean(np.abs(usd - p_usd))),
            "binned_accuracy": float(np.mean(c == cp)), "within_one": float(np.mean(np.abs(c - cp) <= 1)),
            "two_plus_off": float(np.mean(np.abs(c - cp) >= 2)),
            "upper_middle_recall": float(np.mean(cp[c == 2] == 2))}
