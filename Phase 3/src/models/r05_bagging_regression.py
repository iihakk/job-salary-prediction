"""Bagging (Lec 10, 13) for regression: average of models trained on bootstrap samples of the training set.

Two base models on purpose: a full regression tree (unstable, high variance) and linear regression
(stable). Lec 13: combining models only helps when they disagree, so bagging should help the tree
much more than the linear model.
"""
import _path  # noqa: F401
from sklearn.ensemble import BaggingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from common import load_data, run_experiment, SEED


def main(data=None):
    data = data or load_data()
    run_experiment("reg_bagging_trees", "ensemble", "regression",
                   lambda n_estimators, min_samples_leaf: BaggingRegressor(DecisionTreeRegressor(min_samples_leaf=min_samples_leaf),
                                                                           n_estimators=n_estimators, random_state=SEED),
                   {"n_estimators": [100], "min_samples_leaf": [1, 5, 20]}, data)
    run_experiment("reg_bagging_linear", "ensemble", "regression",
                   lambda n_estimators: BaggingRegressor(LinearRegression(), n_estimators=n_estimators, random_state=SEED),
                   {"n_estimators": [50]}, data)


if __name__ == "__main__":
    main()
