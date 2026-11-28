"""KNN classification (Lec 3): majority class of the k nearest training rows."""
import _path  # noqa: F401
from sklearn.neighbors import KNeighborsClassifier
from common import load_data, run_experiment


def main(data=None):
    data = data or load_data()
    run_experiment("cls_knn", "distance", "classification",
                   lambda k, metric: KNeighborsClassifier(n_neighbors=k, metric=metric, algorithm="brute"),
                   {"k": [5, 15, 25, 50, 100], "metric": ["euclidean", "manhattan", "cosine"]}, data)


if __name__ == "__main__":
    main()
