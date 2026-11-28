"""Naive Bayes (Lec 11) on the categories directly: P(class) x product of P(feature value | class),
counts smoothed by alpha so that unseen (value, class) pairs do not give a zero probability."""
import _path  # noqa: F401
from sklearn.naive_bayes import CategoricalNB
from common import load_data, run_experiment, CAT_COLS


def main(data=None):
    data = data or load_data()
    cards = [len(data["levels"][c]) for c in CAT_COLS]
    run_experiment("cls_naive_bayes", "probabilistic", "classification",
                   lambda alpha: CategoricalNB(alpha=alpha, min_categories=cards),
                   {"alpha": [0.1, 0.5, 1.0, 2.0, 5.0]}, data, features="categorical")


if __name__ == "__main__":
    main()
