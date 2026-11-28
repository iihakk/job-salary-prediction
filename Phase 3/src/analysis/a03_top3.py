"""Top-3 analysis: variability of the results, the reasons behind it, and tested ways to improve them.

For the top 3 models of each task (results/top3.json, chosen by CV score), with their chosen settings:
  seeds     refit with 5 random seeds (only models with randomness) -> spread of the test score
  drift     train on 2020-2024, test on 2025 (salaries and titles change over time)
  merged    each (higher, lower) salary pair merged into one row at its midpoint, new 80/20 split
  emb       job_title one-hot columns replaced by the 384-value pretrained title embedding (Lec 8)
  clusterK  job_title replaced by one of K title groups from k-means on the embeddings (Lec 15)
plus a vote / average of the top 3 (Lec 13 ensemble of different learning methods).
Writes results/top3_analysis.json and results/kmeans_elbow.csv.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
#worker processes need the same import paths
os.environ["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)])
import prep  # noqa: E402
from a02_ceiling_and_curves import lookup_ceiling  # noqa: E402
from common import PREDS, RESULTS, SEED, cls_metrics, reg_metrics  # noqa: E402
from helpers import encode_frames, fit_score, load_data, load_dedup, load_proto, title_embeddings, with_seed  # noqa: E402

STOCHASTIC = ("random_forest", "bagging", "adaboost", "mlp", "perceptron", "logistic_sgd")
CLUSTER_KS = [10, 20, 40]


def merged_pairs(dedup):
    paired = dedup[dedup.pair_id >= 0]
    mid = paired.groupby("pair_id").agg({**{c: "first" for c in dedup.columns if c not in ("salary_in_usd", "pair_id")},
                                         "salary_in_usd": "mean"}).reset_index()
    out = pd.concat([dedup[dedup.pair_id < 0], mid], ignore_index=True)
    out["log_salary"] = np.log(out["salary_in_usd"])
    out["salary_class"] = prep.salary_class(out["salary_in_usd"])
    return out


def split80(frame):
    tr, te = train_test_split(frame.index, test_size=0.2, stratify=frame["salary_class"], random_state=SEED)
    return frame.loc[np.sort(tr)].reset_index(drop=True), frame.loc[np.sort(te)].reset_index(drop=True)


def grouped_ceiling(train_raw, test_raw):
    cats = prep.fit_categories(train_raw)
    return lookup_ceiling(prep.group_rare(test_raw, cats))


def run_job(key, name, task, features, data, seed):
    proto = load_proto(name)
    model = with_seed(proto, seed) if seed is not None else proto
    score, p = fit_score(model, data, task, features)
    y = data["yte_reg"] if task == "regression" else data["yte_cls"]
    extra = reg_metrics(y, p) if task == "regression" else {k: v for k, v in cls_metrics(y, p).items() if k != "per_class"}
    if task == "classification":
        extra["upper_middle_recall"] = float(np.mean(p[y == 2] == 2))
    return {"key": key, "name": name, "seed": seed, "score": float(score), **{k: v for k, v in extra.items() if k != "confusion"}}


def main():
    top = json.load(open(RESULTS / "top3.json"))
    base = load_data()
    dedup = load_dedup()
    train_raw, test_raw = dedup.loc[base["train"]["row_id"]].reset_index(drop=True), dedup.loc[base["test"]["row_id"]].reset_index(drop=True)

    datasets = {"main": base}
    #drift: older years -> newest year
    datasets["drift"] = encode_frames(dedup[dedup.work_year <= 2024].reset_index(drop=True), dedup[dedup.work_year == 2025].reset_index(drop=True))
    merged = merged_pairs(dedup)
    m_tr, m_te = split80(merged)
    datasets["merged"] = encode_frames(m_tr, m_te)
    vectors = title_embeddings()
    datasets["emb"] = encode_frames(train_raw, test_raw, title_vectors=vectors)
    #k-means on the embeddings of the job titles seen in training; unseen titles go to the nearest centre
    titles = sorted(train_raw["job_title_full"].unique())
    E = np.vstack([vectors[t] for t in titles])
    elbow = []
    for k in [2, 5, 10, 15, 20, 30, 40, 60, 80]:
        elbow.append({"k": k, "sse": float(KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(E).inertia_)})
    pd.DataFrame(elbow).to_csv(RESULTS / "kmeans_elbow.csv", index=False)
    for k in CLUSTER_KS:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(E)
        def assign(frame):
            f = frame.copy()
            f["job_title"] = [f"cluster_{c}" for c in km.predict(np.vstack([vectors[t] for t in f["job_title_full"]]))]
            return f
        datasets[f"cluster{k}"] = encode_frames(assign(train_raw), assign(test_raw))

    info = {"merged_rows": len(merged), "merged_train": len(m_tr), "merged_test": len(m_te),
            "merged_class_share": merged.salary_class.value_counts(normalize=True).sort_index().tolist(),
            "merged_ceiling_test": grouped_ceiling(m_tr, m_te), "main_ceiling_test": grouped_ceiling(train_raw, test_raw),
            "drift_train_rows": int((dedup.work_year <= 2024).sum()), "drift_test_rows": int((dedup.work_year == 2025).sum()),
            "drift_ceiling_test": grouped_ceiling(dedup[dedup.work_year <= 2024], dedup[dedup.work_year == 2025]),
            "emb_columns": int(datasets["emb"]["Xtr"].shape[1])}

    jobs = []
    for task, names in top.items():
        for name in names:
            r = json.load(open(RESULTS / f"{name}.json"))
            feats = r["features"]
            if any(s in name for s in STOCHASTIC):
                jobs += [("seeds", name, task, feats, "main", s) for s in range(5)]
            for key in ["drift", "merged"] + (["emb"] if feats == "onehot" else []) + [f"cluster{k}" for k in CLUSTER_KS]:
                jobs.append((key, name, task, feats, key, None))
    #slowest jobs (kernel SVMs) first so they overlap with the rest
    jobs.sort(key=lambda j: 0 if "svm" in j[1] or "svr" in j[1] else 1)
    print(f"{len(jobs)} refits", flush=True)
    out = Parallel(n_jobs=8, verbose=5)(delayed(run_job)(key, name, task, feats, datasets[dk], seed)
                                        for key, name, task, feats, dk, seed in jobs)

    #vote of the top 3 (classification, ties go to the best model) / average (regression), on the main test set
    ens = {}
    for task, names in top.items():
        preds = [np.load(PREDS / f"{n}.npz")["pred"] for n in names]
        if task == "classification":
            P = np.vstack(preds).astype(int)
            vote = []
            for col in P.T:
                counts = np.bincount(col, minlength=4)
                vote.append(col[0] if counts.max() == 1 else int(np.argmax(counts)))
            y = base["yte_cls"]
            ens[task] = {k: v for k, v in cls_metrics(y, np.array(vote)).items() if k != "per_class"}
            ens[task]["pairwise_agreement"] = {f"{names[i]}|{names[j]}": float(np.mean(P[i] == P[j]))
                                               for i in range(3) for j in range(i + 1, 3)}
        else:
            ens[task] = reg_metrics(base["yte_reg"], np.mean(preds, axis=0))
            ens[task]["pairwise_corr"] = {f"{names[i]}|{names[j]}": float(np.corrcoef(preds[i], preds[j])[0, 1])
                                          for i in range(3) for j in range(i + 1, 3)}
    result = {"info": info, "runs": out, "ensemble_top3": ens}
    with open(RESULTS / "top3_analysis.json", "w") as f:
        json.dump(result, f, indent=1)
    df = pd.DataFrame(out)
    print(df.groupby(["name", "key"])["score"].agg(["mean", "std", "count"]).to_string())
    print(json.dumps(info, indent=1))
    print(json.dumps(ens, indent=1))


if __name__ == "__main__":
    main()
