"""Numbers for the choice of model (Section 8), for the top 3 of each task:
  size      pickled size of the model fitted on the full training set
  latency   median time to predict ONE row, like a single API request (200 calls)
  online    whether the library model can be updated with new rows without a full refit (partial_fit)
Also: the 2025 drift check (mean error on 2025 rows when trained on 2020-2024, per model, plus median
salary per year) and the train in-sample ceiling of the merged-pairs data.
Writes results/serving.json."""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import prep  # noqa: E402
from common import RESULTS  # noqa: E402
from helpers import encode_frames, load_data, load_dedup, load_proto  # noqa: E402
from a03_top3 import merged_pairs, split80  # noqa: E402
from a02_ceiling_and_curves import lookup_ceiling  # noqa: E402


def serve(name, task):
    data = load_data()
    m = load_proto(name)
    y = data["ytr_reg"] if task == "regression" else data["ytr_cls"]
    m.fit(data["Xtr"], y)
    times = []
    for i in range(200):
        row = data["Xte"][i:i + 1]
        t = time.perf_counter()
        m.predict(row)
        times.append(time.perf_counter() - t)
    inner = getattr(m, "regressor_", m)
    return {"name": name, "size_mb": len(pickle.dumps(m)) / 1e6, "latency_ms": float(np.median(times) * 1000),
            "online": hasattr(inner, "partial_fit")}


def drift(name):
    dedup = load_dedup()
    d = encode_frames(dedup[dedup.work_year <= 2024].reset_index(drop=True), dedup[dedup.work_year == 2025].reset_index(drop=True))
    m = load_proto(name).fit(d["Xtr"], d["ytr_reg"])
    err = d["yte_reg"] - m.predict(d["Xte"])
    return {"name": name, "mean_log_error_2025": float(np.mean(err))}


if __name__ == "__main__":
    top = json.load(open(RESULTS / "top3.json"))
    jobs = [delayed(serve)(n, t) for t, names in top.items() for n in names]
    jobs += [delayed(drift)(n) for n in list(dict.fromkeys(top["regression"] + ["reg_linear_regression"]))]
    out = Parallel(n_jobs=6)(jobs)
    dedup = load_dedup()
    merged = merged_pairs(dedup)
    m_tr, _ = split80(merged)
    cats = prep.fit_categories(m_tr)
    res = {"serving": [o for o in out if "size_mb" in o], "drift": [o for o in out if "mean_log_error_2025" in o],
           "median_salary_by_year": {int(k): float(v) for k, v in dedup.groupby("work_year").salary_in_usd.median().items()},
           "rows_by_year": {int(k): int(v) for k, v in dedup.work_year.value_counts().sort_index().items()},
           "merged_train_ceiling": lookup_ceiling(prep.group_rare(m_tr, cats))}
    json.dump(res, open(RESULTS / "serving.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
