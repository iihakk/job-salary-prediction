"""AdaBoost regression (Lec 13): trees trained in sequence, each on a sample that favours the rows
the previous trees got most wrong (scikit-learn's AdaBoost.R2)."""
import _path  # noqa: F401
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
from common import load_data, run_experiment, SEED


def main(data=None):
    data = data or load_data()
    run_experiment("reg_adaboost", "ensemble", "regression",
                   lambda depth, n_estimators, learning_rate: AdaBoostRegressor(DecisionTreeRegressor(max_depth=depth),
                                                                                n_estimators=n_estimators,
                                                                                learning_rate=learning_rate, random_state=SEED),
                   {"depth": [3, 8], "n_estimators": [50, 200], "learning_rate": [0.1, 1.0]}, data)


if __name__ == "__main__":
    main()
