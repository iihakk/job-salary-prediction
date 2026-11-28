"""CART classification tree (Lec 10): binary splits on the one-hot columns, Gini index or entropy,
depth and leaf size chosen by cross-validation."""
import _path  # noqa: F401
from sklearn.tree import DecisionTreeClassifier
from common import load_data, run_experiment, SEED


def main(data=None):
    data = data or load_data()
    run_experiment("cls_cart_tree", "tree", "classification",
                   lambda criterion, max_depth, min_samples_leaf: DecisionTreeClassifier(criterion=criterion, max_depth=max_depth,
                                                                                         min_samples_leaf=min_samples_leaf,
                                                                                         random_state=SEED),
                   {"criterion": ["gini", "entropy"], "max_depth": [5, 10, 20, None], "min_samples_leaf": [1, 5, 20]}, data)


if __name__ == "__main__":
    main()
