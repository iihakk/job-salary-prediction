"""Which salary class should the app show? Two rules, compared by 5-fold CV and then once on the test set.

  estimate     the class that contains the estimated salary (what Phase III did)
  most likely  add the model's usual errors to the estimate (the errors each network makes on the rows it held out
               for early stopping), count how often the result lands in each class, and show the most frequent class
The second rule matters for the High class, which has no upper edge: an estimate a little under $200k is more
often a High salary than an Upper-middle one.
Writes results/class_rule.json.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["PYTHONPATH"] = str(Path(__file__).resolve().parent) + os.pathsep + os.environ.get("PYTHONPATH", "")
import data  # noqa: E402
from final import design  # noqa: E402

EDGES = np.log(data.CLASS_EDGES)


def class_probs(pred_log, errors):
    """Share of (estimate + error) that falls in each of the four classes, for every row."""
    e = np.sort(errors)
    #P(estimate + error < edge) = share of errors below (edge - estimate)
    below = np.stack([np.searchsorted(e, edge - pred_log, side="left") / len(e) for edge in EDGES], axis=1)
    return np.diff(np.concatenate([np.zeros((len(pred_log), 1)), below, np.ones((len(pred_log), 1))], axis=1), axis=1)


def score(y_log, cls_pred):
    c = data.true_class(y_log)
    return {"accuracy": float(np.mean(c == cls_pred)), "within_one": float(np.mean(np.abs(c - cls_pred) <= 1)),
            "two_plus_off": float(np.mean(np.abs(c - cls_pred) >= 2)), "mean_steps_off": float(np.mean(np.abs(c - cls_pred))),
            "recall": [float(np.mean(cls_pred[c == k] == k)) for k in range(4)],
            "predicted_share": [float(np.mean(cls_pred == k)) for k in range(4)]}


def one(fold, seed):
    import torch
    torch.set_num_threads(1)
    from net import SalaryNet
    des = design()
    d = data.variant(des["variant"])
    if fold is None:
        Xtr, ytr, Xva = d["Xtr"], d["ytr"], d["Xte"]
    else:
        tr, va = d["folds"] != fold, d["folds"] == fold
        Xtr, ytr, Xva = d["Xtr"][tr], d["ytr"][tr], d["Xtr"][va]
    m = SalaryNet(**des["net"], seed=seed).fit(Xtr, ytr)
    return fold, m.predict(Xva), ytr[m.val_idx_] - m.predict(Xtr[m.val_idx_])


if __name__ == "__main__":
    des = design()
    d = data.variant(des["variant"])
    jobs = [(f, s) for f in [0, 1, 2, 3, 4, None] for s in des["seeds"]]
    out = Parallel(n_jobs=int(os.environ.get("N_JOBS", 8)))(delayed(one)(*j) for j in jobs)
    res = {}
    cv = {"estimate": [], "most likely": []}
    for f in [0, 1, 2, 3, 4, None]:
        pred = np.mean([p for ff, p, _ in out if ff == f], axis=0)
        err = np.concatenate([e for ff, _, e in out if ff == f])
        y = d["yte"] if f is None else d["ytr"][d["folds"] == f]
        rules = {"estimate": data.to_class(np.exp(pred)), "most likely": class_probs(pred, err).argmax(1)}
        for name, cls in rules.items():
            if f is None:
                res[f"test {name}"] = score(y, cls)
            else:
                cv[name].append(score(y, cls))
        if f is None:
            #how often the true class is one the app gave at least a 25% chance
            P = class_probs(pred, err)
            c = data.true_class(y)
            res["test probability given to the true class, mean"] = float(P[np.arange(len(c)), c].mean())
            res["test high class: mean probability given to High"] = float(P[c == 3, 3].mean())
    for name, rows in cv.items():
        res[f"cv {name}"] = {k: (np.mean([r[k] for r in rows], axis=0).tolist() if isinstance(rows[0][k], list) else float(np.mean([r[k] for r in rows])))
                             for k in rows[0]}
        res[f"cv {name} accuracy per fold"] = [r["accuracy"] for r in rows]
    json.dump(res, open(data.RESULTS / "class_rule.json", "w"), indent=1)
    for k, v in res.items():
        print(k, json.dumps(v if not isinstance(v, dict) else {a: (np.round(b, 3).tolist() if isinstance(b, list) else round(b, 4)) for a, b in v.items()}))
