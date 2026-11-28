"""Random forest regression (Lec 10): bagged CART trees that also sample m features at every split."""
import _path  # noqa: F401
from sklearn.ensemble import RandomForestRegressor
from common import load_data, run_experiment, SEED


def main(data=None):
    data = data or load_data()
    run_experiment("reg_random_forest", "ensemble", "regression",
                   lambda max_features, min_samples_leaf: RandomForestRegressor(n_estimators=200, max_features=max_features,
                                                                                min_samples_leaf=min_samples_leaf,
                                                                                random_state=SEED, n_jobs=1),
                   {"max_features": ["sqrt", 0.33, 0.6], "min_samples_leaf": [1, 3, 10]}, data)


if __name__ == "__main__":
    main()
