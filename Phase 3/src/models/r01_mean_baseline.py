"""Regression baseline: always predict the mean log salary of the training set (R^2 = 0 by definition)."""
import _path  # noqa: F401
from sklearn.dummy import DummyRegressor
from common import load_data, run_experiment


def main(data=None):
    data = data or load_data()
    run_experiment("reg_mean_baseline", "baseline", "regression", lambda: DummyRegressor(strategy="mean"), {}, data)


if __name__ == "__main__":
    main()
