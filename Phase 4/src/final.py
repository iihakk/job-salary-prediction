"""Final comparison of the designed network with the Phase III random forest, and the numbers the design needs.

  python src/final.py cv        seed-averaged network (1, 3, 5, 10 networks) by 5-fold CV, per fold, next to the forest
  python src/final.py test      fit on all training rows, score ONCE on the Phase III test set; size, speed, refit time
  python src/final.py drift     train on 2020-2024, test on 2025 (the Phase III stability check)
Reads the design from results/design.json (written by hand after the study stages). Writes results/final_*.json/csv.
"""
import io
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

N_JOBS = int(os.environ.get("N_JOBS", 8))
ALL_SEEDS = tuple(range(10))


def design():
    d = json.load(open(data.RESULTS / "design.json"))
    d["net"]["hidden"] = tuple(d["net"]["hidden"])
    return d


def fold_preds(variant, fold, seed):
    """Validation predictions of one network on one fold."""
    import torch
    torch.set_num_threads(1)
    from net import SalaryNet
    d = data.variant(variant)
    tr, va = d["folds"] != fold, d["folds"] == fold
    m = SalaryNet(**design()["net"], seed=seed).fit(d["Xtr"][tr], d["ytr"][tr])
    return fold, seed, m.predict(d["Xtr"][va])


def stage_cv():
    des = design()
    v = des["variant"]
    d = data.variant(v)
    out = Parallel(n_jobs=N_JOBS, verbose=1)(delayed(fold_preds)(v, f, s) for f in range(5) for s in ALL_SEEDS)
    preds = {(f, s): p for f, s, p in out}
    rows = []
    rng = np.random.default_rng(0)
    for k in (1, 3, 5, 10):
        #20 random groups of k seeds (all 10 single seeds for k = 1, the one full group for k = 10)
        groups = [(s,) for s in ALL_SEEDS] if k == 1 else [ALL_SEEDS] if k == 10 else \
            [tuple(sorted(rng.choice(ALL_SEEDS, k, replace=False))) for _ in range(20)]
        for g in groups:
            for f in range(5):
                y = d["ytr"][d["folds"] == f]
                rows.append({"networks": k, "group": "-".join(map(str, g)), "fold": f,
                             **data.metrics(y, np.mean([preds[(f, s)] for s in g], axis=0))})
    df = pd.DataFrame(rows)
    df.to_csv(data.RESULTS / "final_cv.csv", index=False)
    cv = df.groupby(["networks", "group"])["r2"].mean().groupby("networks").agg(["mean", "std", "min", "max"])
    per_fold = df.groupby(["networks", "fold"])["r2"].mean().unstack()
    print(cv.round(4)); print(per_fold.round(4))
    forest = pd.read_csv(data.RESULTS / "forest_cv.csv")
    print(forest.pivot(index="variant", columns="fold", values="r2").round(4))


def one_net(variant, seed):
    import torch
    torch.set_num_threads(1)
    from net import SalaryNet
    d = data.variant(variant)
    t = time.time()
    m = SalaryNet(**design()["net"], seed=seed).fit(d["Xtr"], d["ytr"])
    return seed, time.time() - t, m.epochs_, m


def stage_test():
    import torch
    des = design()
    v, seeds = des["variant"], tuple(des["seeds"])
    d = data.variant(v)
    out = Parallel(n_jobs=N_JOBS)(delayed(one_net)(v, s) for s in ALL_SEEDS)
    nets = {s: m for s, _, _, m in out}
    fit_s = {s: t for s, t, _, _ in out}
    single = {s: data.metrics(d["yte"], nets[s].predict(d["Xte"])) for s in ALL_SEEDS}
    ens_pred = np.mean([nets[s].predict(d["Xte"]) for s in seeds], axis=0)
    ens = data.metrics(d["yte"], ens_pred)
    c, cp = data.true_class(d["yte"]), data.to_class(np.exp(ens_pred))
    #other groups of networks, to see how much the test score of the deployed average depends on the seeds
    rng = np.random.default_rng(0)
    groups = [tuple(sorted(rng.choice(ALL_SEEDS, len(seeds), replace=False))) for _ in range(20)]
    group_r2 = [data.metrics(d["yte"], np.mean([nets[s].predict(d["Xte"]) for s in g], axis=0))["r2"] for g in groups] + [ens["r2"]]
    #range shown by the app: fixed offsets = quantiles of the errors each network makes on the 10% of training rows
    #it held out for early stopping (pooled over the networks)
    err = np.concatenate([d["ytr"][nets[s].val_idx_] - nets[s].predict(d["Xtr"][nets[s].val_idx_]) for s in seeds])
    q = {name: float(np.quantile(err, v)) for name, v in (("q10", 0.10), ("q25", 0.25), ("q75", 0.75), ("q90", 0.90))}
    cover = {"cover_25_75": float(np.mean((d["yte"] >= ens_pred + q["q25"]) & (d["yte"] <= ens_pred + q["q75"]))),
             "cover_10_90": float(np.mean((d["yte"] >= ens_pred + q["q10"]) & (d["yte"] <= ens_pred + q["q90"]))),
             "ratio_25_75": float(np.exp(q["q75"] - q["q25"])), "ratio_10_90": float(np.exp(q["q90"] - q["q10"])),
             "factor_low_25": float(np.exp(q["q25"])), "factor_high_75": float(np.exp(q["q75"])),
             "factor_low_10": float(np.exp(q["q10"])), "factor_high_90": float(np.exp(q["q90"]))}
    abs_err = np.abs(np.exp(d["yte"]) - np.exp(ens_pred))
    #serving numbers for the ensemble that would be deployed
    buf = io.BytesIO()
    torch.save([nets[s].net_.state_dict() for s in seeds], buf)
    torch.set_num_threads(1)
    lat = []
    for i in range(200):
        row = d["Xte"][i:i + 1]
        t = time.perf_counter()
        np.mean([nets[s].predict(row) for s in seeds], axis=0)
        lat.append(time.perf_counter() - t)
    #refit time of the whole ensemble, one network after the other on one core
    t = time.time()
    for s in seeds:
        one_net(v, s)
    refit = time.time() - t
    res = {"variant": v, "seeds": list(seeds), "ensemble_test": ens,
           "ensemble_groups_min": float(np.min(group_r2)), "ensemble_groups_max": float(np.max(group_r2)),
           "range_offsets_log": q, "range_test": cover, "median_abs_error_usd": float(np.median(abs_err)),
           "confusion": [[int(np.sum((c == i) & (cp == j))) for j in range(4)] for i in range(4)],
           "ensemble_recall": [float(np.mean(cp[c == k] == k)) for k in range(4)],
           "ensemble_predicted_share": [float(np.mean(cp == k)) for k in range(4)],
           "single_test_r2": {str(s): single[s]["r2"] for s in ALL_SEEDS},
           "single_test_r2_mean": float(np.mean([single[s]["r2"] for s in ALL_SEEDS])),
           "single_test_r2_min": float(np.min([single[s]["r2"] for s in ALL_SEEDS])),
           "single_test_r2_max": float(np.max([single[s]["r2"] for s in ALL_SEEDS])),
           "single_fit_seconds_mean": float(np.mean(list(fit_s.values()))), "ensemble_refit_seconds_one_core": refit,
           "size_mb": buf.getbuffer().nbytes / 1e6, "latency_ms": float(np.median(lat) * 1000),
           "params_per_network": nets[seeds[0]].n_params_}
    np.savez_compressed(data.RESULTS / "final_test_pred.npz", pred=ens_pred)
    json.dump(res, open(data.RESULTS / "final_test.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


def drift_net(seed, title_vectors_on):
    import torch
    torch.set_num_threads(1)
    from net import SalaryNet
    dedup = data.p3h.load_dedup()
    old, new = dedup[dedup.work_year <= 2024].reset_index(drop=True), dedup[dedup.work_year == 2025].reset_index(drop=True)
    oh = data.p3h.encode_frames(old, new)
    Xtr, Xte = oh["Xtr"], oh["Xte"]
    if title_vectors_on:
        em = data.p3h.encode_frames(old, new, title_vectors=data.title_vectors())
        n_other = em["Xtr"].shape[1] - 384
        if title_vectors_on == "emb":
            Xtr, Xte = em["Xtr"], em["Xte"]
        else:
            Xtr, Xte = np.hstack([Xtr, em["Xtr"][:, n_other:]]), np.hstack([Xte, em["Xte"][:, n_other:]])
    m = SalaryNet(**design()["net"], seed=seed).fit(Xtr, oh["ytr_reg"])
    return oh["yte_reg"], m.predict(Xte)


def stage_drift():
    des = design()
    mode = {"onehot": None, "emb": "emb", "both": "both"}[des["variant"]]
    out = Parallel(n_jobs=N_JOBS)(delayed(drift_net)(s, mode) for s in des["seeds"])
    y, p = out[0][0], np.mean([o[1] for o in out], axis=0)
    res = {"train_2020_2024_test_2025": data.metrics(y, p), "mean_log_error_2025": float(np.mean(y - p)),
           "single_r2": [data.metrics(y, o[1])["r2"] for o in out]}
    json.dump(res, open(data.RESULTS / "final_drift.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"cv": stage_cv, "test": stage_test, "drift": stage_drift}[sys.argv[1]]()
