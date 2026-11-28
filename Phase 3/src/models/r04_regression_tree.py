"""CART regression tree (Lec 10): binary splits chosen by the sum of squared errors.
max_depth and min_samples_leaf stop the tree early (pre-pruning), chosen by cross-validation."""
import _path  # noqa: F401
from sklearn.tree import DecisionTreeRegressor
from common import load_data, run_experiment, SEED


def main(data=None):
    data = data or load_data()
    run_experiment("reg_cart_tree", "tree", "regression",
                   lambda max_depth, min_samples_leaf: DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                                                             random_state=SEED),
                   {"max_depth": [5, 10, 20, None], "min_samples_leaf": [1, 5, 20, 50]}, data)


if __name__ == "__main__":
    main()
