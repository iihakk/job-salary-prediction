"""Salary range for the app: two ways to turn the network into a range, compared by 5-fold CV.

  fixed     train the plain network, then add fixed offsets to its prediction: the 10/25/75/90% quantiles of its
            errors on the 10% of training rows it held out for early stopping (the same width for every job)
  learned   give the network four extra outputs trained with the pinball loss, one per quantile, so the width can
            change with the job
Reports the coverage of the 25-75% and 10-90% ranges, their average width, and the pinball loss (lower is better).
Writes results/range.csv."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["PYTHONPATH"] = str(Path(__file__).resolve().parent) + os.pathsep + os.environ.get("PYTHONPATH", "")
import data  # noqa: E402
from study import BASE, best_arch  # noqa: E402

Q = (0.10, 0.25, 0.75, 0.90)
SEEDS = (0, 1, 2)


def pinball(y, q_pred, q):
    e = y - q_pred
    return float(np.mean(np.maximum(q * e, (q - 1) * e)))


def run(method, variant, fold, seed):
    import torch
    torch.set_num_threads(1)
    from net import SalaryNet
    d = data.variant(variant)
    tr, va = d["folds"] != fold, d["folds"] == fold
    Xtr, ytr, Xva, yva = d["Xtr"][tr], d["ytr"][tr], d["Xtr"][va], d["ytr"][va]
    h, a = best_arch()
    cfg = {**BASE, "hidden": h, "activation": a}
    if method == "fixed":
        m = SalaryNet(**cfg, seed=seed).fit(Xtr, ytr)
        err = ytr[m.val_idx_] - m.predict(Xtr[m.val_idx_])
        point = m.predict(Xva)
        quant = point[:, None] + np.quantile(err, Q)[None, :]
    else:
        m = SalaryNet(**cfg, quantiles=Q, seed=seed).fit(Xtr, ytr)
        point, quant = m.predict(Xva), m.predict_quantiles(Xva)
    row = {"method": method, "variant": variant, "fold": fold, "seed": seed, "r2": data.metrics(yva, point)["r2"],
           "cover_25_75": float(np.mean((yva >= quant[:, 1]) & (yva <= quant[:, 2]))),
           "cover_10_90": float(np.mean((yva >= quant[:, 0]) & (yva <= quant[:, 3]))),
           #width as a ratio: upper end divided by lower end
           "ratio_25_75": float(np.mean(np.exp(quant[:, 2] - quant[:, 1]))),
           "ratio_10_90": float(np.mean(np.exp(quant[:, 3] - quant[:, 0]))),
           "ratio_25_75_min": float(np.exp(quant[:, 2] - quant[:, 1]).min()), "ratio_25_75_max": float(np.exp(quant[:, 2] - quant[:, 1]).max()),
           "crossed": float(np.mean(np.diff(quant, axis=1).min(axis=1) < 0)),
           "pinball": float(np.mean([pinball(yva, quant[:, k], q) for k, q in enumerate(Q)]))}
    for k, q in enumerate(Q):
        row[f"below_q{int(q * 100)}"] = float(np.mean(yva < quant[:, k]))
    return row


if __name__ == "__main__":
    variant = sys.argv[1] if len(sys.argv) > 1 else "onehot"
    jobs = [(m, variant, f, s) for m in ("fixed", "learned") for f in range(5) for s in SEEDS]
    df = pd.DataFrame(Parallel(n_jobs=int(os.environ.get("N_JOBS", 8)), verbose=1)(delayed(run)(*j) for j in jobs))
    df.to_csv(data.RESULTS / "range.csv", index=False)
    with pd.option_context("display.width", 250):
        print(df.groupby("method").mean(numeric_only=True).drop(columns=["fold", "seed"]).round(4).T)
