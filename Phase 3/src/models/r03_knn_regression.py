"""KNN regression (Lec 3): average log salary of the k nearest training rows."""
import _path  # noqa: F401
from sklearn.neighbors import KNeighborsRegressor
from common import load_data, run_experiment


def main(data=None):
    data = data or load_data()
    run_experiment("reg_knn", "distance", "regression",
                   lambda k, metric: KNeighborsRegressor(n_neighbors=k, metric=metric, algorithm="brute"),
                   {"k": [5, 15, 25, 50, 100], "metric": ["euclidean", "manhattan", "cosine"]}, data)


if __name__ == "__main__":
    main()
