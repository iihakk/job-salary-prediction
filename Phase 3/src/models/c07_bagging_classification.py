"""Bagging (Lec 10, 13) for classification: majority vote of models trained on bootstrap samples.
Base models: a full CART tree (unstable) and logistic regression (stable), to test the Lec 13 claim
that combining near-identical classifiers adds nothing."""
import _path  # noqa: F401
from sklearn.ensemble import BaggingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.tree import DecisionTreeClassifier
from common import load_data, run_experiment, SEED


def main(data=None):
    data = data or load_data()
    run_experiment("cls_bagging_trees", "ensemble", "classification",
                   lambda n_estimators, min_samples_leaf: BaggingClassifier(DecisionTreeClassifier(min_samples_leaf=min_samples_leaf),
                                                                            n_estimators=n_estimators, random_state=SEED),
                   {"n_estimators": [100], "min_samples_leaf": [1, 5, 20]}, data)
    run_experiment("cls_bagging_logistic", "ensemble", "classification",
                   lambda n_estimators: BaggingClassifier(OneVsRestClassifier(LogisticRegression(penalty=None, max_iter=2000)),
                                                          n_estimators=n_estimators, random_state=SEED),
                   {"n_estimators": [25]}, data)


if __name__ == "__main__":
    main()
