"""AdaBoost (Lec 13): trees trained in sequence, rows the previous tree misclassified get more weight
(scikit-learn's multi-class SAMME version)."""
import _path  # noqa: F401
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from common import load_data, run_experiment, SEED


def main(data=None):
    data = data or load_data()
    run_experiment("cls_adaboost", "ensemble", "classification",
                   lambda depth, n_estimators, learning_rate: AdaBoostClassifier(DecisionTreeClassifier(max_depth=depth),
                                                                                 n_estimators=n_estimators,
                                                                                 learning_rate=learning_rate, random_state=SEED),
                   {"depth": [1, 3, 6], "n_estimators": [100, 300], "learning_rate": [0.5, 1.0]}, data)


if __name__ == "__main__":
    main()
