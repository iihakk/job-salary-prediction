"""Classification baseline: always predict the largest class of the training set (Lower-middle)."""
import _path  # noqa: F401
from sklearn.dummy import DummyClassifier
from common import load_data, run_experiment


def main(data=None):
    data = data or load_data()
    run_experiment("cls_majority_baseline", "baseline", "classification",
                   lambda: DummyClassifier(strategy="most_frequent"), {}, data)


if __name__ == "__main__":
    main()
