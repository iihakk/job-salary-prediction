"""Why the scores are where they are.

1. Ceiling: many rows share the exact same 7 feature values but have different salaries. The best any
   model can do on such a group is predict its mean (regression) or its most common class
   (classification). Computing that on the test set itself gives an upper bound for any model.
2. The (higher, lower) salary pairs: how often the two ends fall in different classes, and why the
   Upper-middle class is rarely the most common class of a feature combination.
3. Learning curve: test score of a few fast models trained on 5% ... 100% of the training set.
Writes results/ceiling.json and results/learning_curve.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import fit_score, load_data, load_dedup, load_proto  # noqa: E402
from common import CAT_COLS, RESULTS, SEED  # noqa: E402


def lookup_ceiling(frame):
    g = frame.groupby(CAT_COLS)
    mean_pred = g["log_salary"].transform("mean")
    major = g["salary_class"].transform(lambda s: s.value_counts().index[0])
    return {"r2": float(r2_score(frame["log_salary"], mean_pred)), "accuracy": float(accuracy_score(frame["salary_class"], major)),
            "distinct_feature_vectors": int(g.ngroups), "rows": len(frame)}


def lookup_model(train, test):
    """'memorise the training set': predict the mean / most common class of identical training rows."""
    g = train.groupby(CAT_COLS)
    means = g["log_salary"].mean().rename("m")
    major = g["salary_class"].agg(lambda s: s.value_counts().index[0]).rename("c")
    t = test.join(means, on=CAT_COLS).join(major, on=CAT_COLS)
    seen = t["m"].notna()
    t["m"] = t["m"].fillna(train["log_salary"].mean())
    t["c"] = t["c"].fillna(train["salary_class"].value_counts().index[0]).astype(int)
    return {"r2": float(r2_score(t["log_salary"], t["m"])), "accuracy": float(accuracy_score(t["salary_class"], t["c"])),
            "test_rows_with_identical_train_row": float(seen.mean())}


def class_majority_shares(frame):
    """For each class: share of its rows that sit in a feature group where that class is the most common."""
    g = frame.groupby(CAT_COLS)["salary_class"]
    major = g.transform(lambda s: s.value_counts().index[0])
    return {k: float((major[frame.salary_class == k] == k).mean()) for k in range(4)}


def pair_stats(dedup):
    p = dedup[dedup.pair_id >= 0].sort_values(["pair_id", "salary_in_usd"])
    lo, hi = p.groupby("pair_id").first(), p.groupby("pair_id").last()
    ratio = hi["salary_in_usd"] / lo["salary_in_usd"]
    out = {"pairs": int(len(lo)), "rows_in_pairs": float((dedup.pair_id >= 0).mean()),
           "median_high_to_low_ratio": float(ratio.median()),
           "pairs_with_ends_in_different_classes": float((hi["salary_class"] != lo["salary_class"]).mean()),
           "log_variance_share_within_pairs": float(((p["log_salary"] - p.groupby("pair_id")["log_salary"].transform("mean")) ** 2).sum()
                                                    / ((dedup["log_salary"] - dedup["log_salary"].mean()) ** 2).sum())}
    #upper-middle rows that are one end of a pair: class of the other end
    other = pd.concat([hi.loc[lo.salary_class == 2, "salary_class"], lo.loc[hi.salary_class == 2, "salary_class"]])
    out["upper_middle_partner_class_share"] = {int(k): float(v) for k, v in other.value_counts(normalize=True).sort_index().items()}
    out["upper_middle_rows_in_pairs"] = float((p.salary_class == 2).sum() / (dedup.salary_class == 2).sum())
    return out


def learning_curve(data):
    models = [("cls_logistic_exact", "classification", "onehot"), ("cls_naive_bayes", "classification", "categorical"),
              ("cls_random_forest", "classification", "onehot"), ("reg_linear_regression", "regression", "onehot"),
              ("reg_random_forest", "regression", "onehot")]
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(data["ytr_cls"]))
    rows = []
    for frac in [0.05, 0.1, 0.25, 0.5, 1.0]:
        idx = np.sort(order[:int(frac * len(order))])
        sub = {**data, "Xtr": data["Xtr"][idx], "Ctr": data["Ctr"][idx], "ytr_reg": data["ytr_reg"][idx], "ytr_cls": data["ytr_cls"][idx]}
        for name, task, feats in models:
            try:
                score, _ = fit_score(load_proto(name), sub, task, feats)
            except FileNotFoundError:
                continue
            rows.append({"model": name, "train_rows": len(idx), "fraction": frac, "test_score": float(score)})
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def main():
    data = load_data()
    tr, te = data["train"], data["test"]
    dedup = load_dedup()
    out = {"ceiling_test_in_sample": lookup_ceiling(te), "ceiling_train_in_sample": lookup_ceiling(tr),
           "lookup_model_train_to_test": lookup_model(tr, te),
           "class_majority_share_test": class_majority_shares(te), "class_share_test": te.salary_class.value_counts(normalize=True).sort_index().tolist(),
           "pairs": pair_stats(dedup)}
    print(json.dumps(out, indent=1))
    with open(RESULTS / "ceiling.json", "w") as f:
        json.dump(out, f, indent=1)
    learning_curve(data).to_csv(RESULTS / "learning_curve.csv", index=False)


if __name__ == "__main__":
    main()
