"""Random forest classification (Lec 10): unpruned CART trees on bootstrap samples, m features tried
at every split, majority vote."""
import _path  # noqa: F401
from sklearn.ensemble import RandomForestClassifier
from common import load_data, run_experiment, SEED


def main(data=None):
    data = data or load_data()
    run_experiment("cls_random_forest", "ensemble", "classification",
                   lambda max_features, min_samples_leaf: RandomForestClassifier(n_estimators=200, max_features=max_features,
                                                                                 min_samples_leaf=min_samples_leaf,
                                                                                 random_state=SEED, n_jobs=1),
                   {"max_features": ["sqrt", 0.33, 0.6], "min_samples_leaf": [1, 3, 10]}, data)


if __name__ == "__main__":
    main()
