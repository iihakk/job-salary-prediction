"""The Phase III random forest (200 trees, max_features 0.33, min_samples_leaf 3) re-scored fold by fold, on the
Phase III one-hot inputs and on the title-embedding inputs, so the network can be compared with it on equal terms.
Writes results/forest_cv.csv.  Usage: python src/forest.py [variant ...]"""
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402


def forest(seed=42, n_jobs=8):
    return RandomForestRegressor(n_estimators=200, max_features=0.33, min_samples_leaf=3, random_state=seed, n_jobs=n_jobs)


if __name__ == "__main__":
    variants = sys.argv[1:] or ["onehot", "emb"]
    out = data.RESULTS / "forest_cv.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    rows = [r for r in rows if r["variant"] not in variants]
    for v in variants:
        d = data.variant(v)
        for fold in range(5):
            tr, va = d["folds"] != fold, d["folds"] == fold
            t = time.time()
            m = forest().fit(d["Xtr"][tr], d["ytr"][tr])
            row = {"variant": v, "fold": fold, "fit_seconds": time.time() - t, **data.metrics(d["ytr"][va], m.predict(d["Xtr"][va]))}
            rows.append(row)
            print(v, fold, round(row["r2"], 4), f"{row['fit_seconds']:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).groupby("variant")[["r2", "rmse_usd", "mae_usd", "fit_seconds"]].mean().round(4))
