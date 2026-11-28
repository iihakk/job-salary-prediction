"""Collects every results/*.json into one table per task, ranks the models by cross-validated score
(never by test score) and writes results/summary_*.csv, tables/*.tex and results/top3.json.

Top 3 = the three best distinct model families by mean CV score, baselines and the beyond-course networks excluded
(e.g. exact and SGD logistic regression count as one family; so do naive Bayes and a Bayesian
network that ends up with the naive Bayes structure).
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import RESULTS, ROOT  # noqa: E402

TABLES = ROOT / "tables"
NAMES = {
    "reg_mean_baseline": ("Mean baseline", "baseline"), "reg_linear_regression": ("Linear regression", "linear"),
    "reg_knn": ("KNN", "knn"), "reg_cart_tree": ("CART regression tree", "tree"),
    "reg_bagging_trees": ("Bagging (trees)", "bagging"), "reg_bagging_linear": ("Bagging (linear regression)", "linear"),
    "reg_random_forest": ("Random forest", "random_forest"), "reg_adaboost": ("AdaBoost (trees)", "adaboost"),
    "reg_mlp": ("Neural network (sigmoid MLP)", "mlp"), "reg_svr_linear": ("SVR, linear", "svm"),
    "reg_svr_rbf": ("SVR, RBF kernel", "svm"),
    "cls_majority_baseline": ("Majority baseline", "baseline"), "cls_logistic_sgd": ("Logistic regression (SGD)", "logistic"),
    "cls_logistic_exact": ("Logistic regression (exact)", "logistic"), "cls_perceptron": ("Perceptron", "perceptron"),
    "cls_knn": ("KNN", "knn"), "cls_id3": ("ID3 tree", "tree"), "cls_c45": ("C4.5 tree", "tree"),
    "cls_cart_tree": ("CART tree", "tree"), "cls_bagging_trees": ("Bagging (trees)", "bagging"),
    "cls_bagging_logistic": ("Bagging (logistic regression)", "logistic"), "cls_random_forest": ("Random forest", "random_forest"),
    "cls_adaboost": ("AdaBoost (trees)", "adaboost"), "cls_naive_bayes": ("Naive Bayes", "bayes"),
    "cls_bayesian_network": ("Bayesian network", "bayes"), "cls_svm_linear": ("SVM, linear", "svm"),
    "cls_svm_poly": ("SVM, polynomial kernel", "svm"), "cls_svm_rbf": ("SVM, RBF kernel", "svm"),
    "cls_svm_sigmoid": ("SVM, sigmoid kernel", "svm"), "cls_mlp": ("Neural network (sigmoid MLP)", "mlp"),
    "reg_mlp_adam": ("Neural network (ReLU, Adam)", "mlp"), "cls_mlp_adam": ("Neural network (ReLU, softmax, Adam)", "mlp"),
}


def short_params(p):
    if not p:
        return "none"
    return ", ".join(f"{k}={'+'.join(map(str, v)) if isinstance(v, list) else v}" for k, v in p.items())


def load():
    rows = []
    for f in sorted(RESULTS.glob("*.json")):
        r = json.load(open(f))
        if "task" not in r or r["name"] not in NAMES:
            continue
        label, family = NAMES[r["name"]]
        t = r["test"]
        row = {"name": r["name"], "model": label, "family": family, "task": r["task"],
               "best_params": short_params(r["best_params"]), "n_settings": len(r["cv"]), "cv_rows": r["cv_rows"],
               "cv_mean": r["cv_best_mean"], "cv_std": r["cv_best_std"], "train_score": r["train_score"],
               "fit_seconds": r["fit_seconds"], "predict_seconds": r["predict_seconds"]}
        if r["task"] == "regression":
            row.update({"test_r2": t["r2"], "rmse_log": t["rmse_log"], "rmse_usd": t["rmse_usd"],
                        "binned_accuracy": t["binned_accuracy"], "binned_within_one": t["binned_within_one"]})
        else:
            row.update({"test_accuracy": t["accuracy"], "macro_f1": t["macro_f1"], "within_one": t["within_one"],
                        "macro_auc": t.get("macro_auc"), "upper_middle_recall": t["per_class"]["Upper-middle"]["recall"]})
        rows.append(row)
    return pd.DataFrame(rows)


#outside the course scope: reported for comparison, but kept out of the top 3 and the choice
BEYOND = {"reg_mlp_adam", "cls_mlp_adam"}


def top3(df):
    ranked = df[(df.family != "baseline") & (~df["name"].isin(BEYOND))].sort_values("cv_mean", ascending=False)
    picked, fams = [], set()
    for _, r in ranked.iterrows():
        if r.family not in fams:
            picked.append(r["name"])
            fams.add(r.family)
        if len(picked) == 3:
            break
    return picked


def main():
    df = load()
    TABLES.mkdir(exist_ok=True)
    out = {}
    for task in ["regression", "classification"]:
        d = df[df.task == task].sort_values("cv_mean", ascending=False).reset_index(drop=True)
        d.to_csv(RESULTS / f"summary_{task}.csv", index=False)
        out[task] = top3(d)
        cols = (["model", "cv_mean", "cv_std", "test_r2", "rmse_usd", "binned_accuracy", "fit_seconds"] if task == "regression"
                else ["model", "cv_mean", "cv_std", "test_accuracy", "macro_f1", "within_one", "macro_auc", "fit_seconds"])
        print(f"\n{task} (sorted by CV score)\n" + d[cols].to_string(float_format=lambda v: f"{v:.4f}"))
        print("top 3:", out[task])
    with open(RESULTS / "top3.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
