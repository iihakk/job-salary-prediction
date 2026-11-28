"""Shared code for every Phase III model script: data loading, cross-validation, metrics, saving.

Every model script calls run_experiment(), which
  1. tries every setting in the grid with 5-fold cross-validation on the training set,
  2. keeps the setting with the best mean validation score (R^2 or accuracy),
  3. refits it on the whole training set and scores it once on the test set,
  4. writes results/<name>.json and the test predictions to results/preds/<name>.npz.
The test set is never used to choose anything.
"""
from pathlib import Path
import itertools
import os
import json
import time

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import (accuracy_score, confusion_matrix, mean_squared_error,
                             precision_recall_fscore_support, r2_score, roc_auc_score)

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data/processed"
RESULTS = ROOT / "results"
PREDS = RESULTS / "preds"
CLASS_EDGES = [100_000, 150_000, 200_000]
CLASS_NAMES = ["Low", "Lower-middle", "Upper-middle", "High"]
CAT_COLS = ["work_year", "experience_level", "employment_type", "job_title",
            "employee_residence", "remote_ratio", "company_size"]
N_JOBS = int(os.environ.get("N_JOBS", 8))
SEED = 42


def load_data():
    """Everything the model scripts need, as one dict."""
    tr = pd.read_csv(PROCESSED / "train_categorical.csv", keep_default_na=False, dtype={"remote_ratio": str})
    te = pd.read_csv(PROCESSED / "test_categorical.csv", keep_default_na=False, dtype={"remote_ratio": str})
    Xtr = pd.read_csv(PROCESSED / "train_onehot.csv")
    Xte = pd.read_csv(PROCESSED / "test_onehot.csv")
    #integer codes for the models that work on categories directly (naive Bayes, Bayesian network, ID3, C4.5)
    codes_tr, codes_te, levels = [], [], {}
    for c in CAT_COLS:
        cats = sorted(set(tr[c].astype(str)) | set(te[c].astype(str)))
        levels[c] = cats
        codes_tr.append(pd.Categorical(tr[c].astype(str), categories=cats).codes)
        codes_te.append(pd.Categorical(te[c].astype(str), categories=cats).codes)
    return {"Xtr": Xtr.to_numpy(np.float32), "Xte": Xte.to_numpy(np.float32), "feature_names": list(Xtr.columns),
            "Ctr": np.column_stack(codes_tr), "Cte": np.column_stack(codes_te), "levels": levels,
            "ytr_reg": tr["log_salary"].to_numpy(), "yte_reg": te["log_salary"].to_numpy(),
            "ytr_cls": tr["salary_class"].to_numpy(), "yte_cls": te["salary_class"].to_numpy(),
            "usd_tr": tr["salary_in_usd"].to_numpy(float), "usd_te": te["salary_in_usd"].to_numpy(float),
            "folds": tr["fold"].to_numpy(), "train": tr, "test": te}


def to_class(usd):
    return np.searchsorted(np.asarray(CLASS_EDGES, dtype=float), np.asarray(usd, dtype=float), side="right")


# ---------------- metrics ----------------
def reg_metrics(y_log, p_log):
    """R^2 and RMSE on log salary, RMSE in dollars, and the class accuracy after binning the prediction."""
    usd, p_usd = np.exp(y_log), np.exp(p_log)
    c_true, c_pred = to_class(usd), to_class(p_usd)
    return {"r2": r2_score(y_log, p_log), "rmse_log": float(np.sqrt(mean_squared_error(y_log, p_log))),
            "rmse_usd": float(np.sqrt(mean_squared_error(usd, p_usd))),
            "binned_accuracy": accuracy_score(c_true, c_pred),
            "binned_within_one": float(np.mean(np.abs(c_true - c_pred) <= 1))}


def cls_metrics(y, p, scores=None):
    """Accuracy, per-class and macro precision / recall / F1, within-one-class accuracy, macro AUC."""
    prec, rec, f1, sup = precision_recall_fscore_support(y, p, labels=range(4), zero_division=0)
    cm = confusion_matrix(y, p, labels=range(4))
    out = {"accuracy": accuracy_score(y, p), "macro_precision": float(prec.mean()), "macro_recall": float(rec.mean()),
           "macro_f1": float(f1.mean()), "within_one": float(np.mean(np.abs(np.asarray(y) - np.asarray(p)) <= 1)),
           "per_class": {CLASS_NAMES[k]: {"precision": float(prec[k]), "recall": float(rec[k]), "f1": float(f1[k]),
                                          #per-class accuracy = (TP + TN) / all, one class against the rest
                                          "accuracy": float((cm.sum() - cm[k].sum() - cm[:, k].sum() + 2 * cm[k, k]) / cm.sum()),
                                          "support": int(sup[k])} for k in range(4)},
           "confusion": cm.tolist()}
    if scores is not None and np.ndim(scores) == 2 and scores.shape[1] == 4:
        #one-vs-rest AUC per class, averaged; works for probabilities and for SVM / perceptron decision scores
        out["macro_auc"] = float(np.mean([roc_auc_score(np.asarray(y) == k, scores[:, k]) for k in range(4)]))
    return out


def get_scores(model, X):
    for fn in ("predict_proba", "decision_function"):
        if hasattr(model, fn):
            try:
                return np.asarray(getattr(model, fn)(X))
            except (AttributeError, NotImplementedError):
                continue
    return None


# ---------------- cross-validation ----------------
def grid_list(grid):
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*[grid[k] for k in keys])]


def _fit_score(make_model, params, X, y, tr_idx, va_idx, task):
    model = make_model(**params)
    t = time.time()
    model.fit(X[tr_idx], y[tr_idx])
    fit_s = time.time() - t
    p = model.predict(X[va_idx])
    score = r2_score(y[va_idx], p) if task == "regression" else accuracy_score(y[va_idx], p)
    return score, fit_s


def cross_validate(make_model, grid, X, y, folds, task, n_jobs=N_JOBS):
    """Mean and spread of the validation score of every setting over the 5 folds."""
    settings = grid_list(grid)
    jobs = [(i, k) for i in range(len(settings)) for k in np.unique(folds)]
    out = Parallel(n_jobs=n_jobs)(delayed(_fit_score)(make_model, settings[i], X, y,
                                                      np.where(folds != k)[0], np.where(folds == k)[0], task)
                                  for i, k in jobs)
    rows = []
    for i, s in enumerate(settings):
        sc = [out[j][0] for j, (ii, _) in enumerate(jobs) if ii == i]
        ft = [out[j][1] for j, (ii, _) in enumerate(jobs) if ii == i]
        rows.append({"params": s, "cv_mean": float(np.mean(sc)), "cv_std": float(np.std(sc)),
                     "cv_folds": [float(v) for v in sc], "fit_seconds_per_fold": float(np.mean(ft))})
    return rows


def jsonable(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, tuple):
        return list(v)
    return v if isinstance(v, (int, float, str, bool, type(None), list, dict)) else str(v)


def run_experiment(name, family, task, make_model, grid, data, features="onehot", note="",
                   cv_subsample=None, n_jobs=N_JOBS):
    """Grid search with 5-fold CV on train, refit the best setting on all of train, score it on test."""
    X_tr = data["Xtr"] if features == "onehot" else data["Ctr"]
    X_te = data["Xte"] if features == "onehot" else data["Cte"]
    y_tr = data["ytr_reg"] if task == "regression" else data["ytr_cls"]
    y_te = data["yte_reg"] if task == "regression" else data["yte_cls"]
    folds = data["folds"]
    cv_rows_idx = np.arange(len(y_tr))
    if cv_subsample:
        #kernel SVMs: training time grows much faster than n, so the grid is searched on a stratified subsample
        rng = np.random.default_rng(SEED)
        cls = data["ytr_cls"]
        cv_rows_idx = np.sort(np.concatenate([rng.choice(np.where(cls == c)[0], int(round(cv_subsample * np.mean(cls == c))),
                                                         replace=False) for c in range(4)]))
    t0 = time.time()
    rows = cross_validate(make_model, grid, X_tr[cv_rows_idx], y_tr[cv_rows_idx], folds[cv_rows_idx], task, n_jobs)
    cv_seconds = time.time() - t0
    best = max(rows, key=lambda r: r["cv_mean"])

    model = make_model(**best["params"])
    t = time.time()
    model.fit(X_tr, y_tr)
    fit_s = time.time() - t
    t = time.time()
    p = model.predict(X_te)
    pred_s = time.time() - t
    if task == "regression":
        test = reg_metrics(y_te, p)
        scores = None
    else:
        scores = get_scores(model, X_te)
        test = cls_metrics(y_te, p, scores)
    p_tr = model.predict(X_tr)
    train_score = r2_score(y_tr, p_tr) if task == "regression" else accuracy_score(y_tr, p_tr)

    result = {"name": name, "family": family, "task": task, "features": features, "note": note,
              "grid": {k: [jsonable(v) for v in vals] for k, vals in grid.items()},
              "cv_rows": int(len(cv_rows_idx)), "cv_seconds": round(cv_seconds, 1),
              "cv": [{**r, "params": {k: jsonable(v) for k, v in r["params"].items()}} for r in rows],
              "best_params": {k: jsonable(v) for k, v in best["params"].items()},
              "cv_best_mean": best["cv_mean"], "cv_best_std": best["cv_std"], "cv_best_folds": best["cv_folds"],
              "train_score": float(train_score), "fit_seconds": round(fit_s, 2), "predict_seconds": round(pred_s, 2),
              "test": test}
    RESULTS.mkdir(exist_ok=True)
    PREDS.mkdir(exist_ok=True)
    with open(RESULTS / f"{name}.json", "w") as f:
        json.dump(result, f, indent=1)
    np.savez_compressed(PREDS / f"{name}.npz", pred=p, **({"scores": scores} if scores is not None else {}))
    #unfitted copy of the chosen setting, so the analysis scripts can refit it on other data / seeds
    (RESULTS / "models").mkdir(exist_ok=True)
    joblib.dump(make_model(**best["params"]), RESULTS / "models" / f"{name}.pkl")
    metric = "r2" if task == "regression" else "accuracy"
    print(f"{name:32s} best {result['best_params']}  cv {best['cv_mean']:.4f} +- {best['cv_std']:.4f}  "
          f"test {metric} {test[metric]:.4f}  fit {fit_s:.1f}s  (cv took {cv_seconds:.0f}s)", flush=True)
    return result, model
