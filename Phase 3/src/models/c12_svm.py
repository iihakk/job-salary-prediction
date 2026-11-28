"""Support vector machines (Lec 12), all four kernels from the slides.

Linear SVM is tuned on the full training set. The kernel SVMs (polynomial, RBF, sigmoid) are tuned on a
stratified 10,000-row subsample (training time grows much faster than the number of rows, Lec 12 cons)
and the best setting of each is then refit on all 57,530 training rows. Multi-class: one-vs-one votes.
"""
import _path  # noqa: F401
from sklearn.svm import SVC, LinearSVC
from common import load_data, run_experiment, SEED

KERNEL_GRIDS = {
    "poly": {"C": [0.3, 1.0, 3.0], "degree": [2, 3]},
    "rbf": {"C": [0.3, 1.0, 3.0, 10.0], "gamma": ["scale", 0.01, 0.1]},
    "sigmoid": {"C": [0.1, 1.0], "gamma": ["scale", 0.01]},
}


def kernel_svm(kernel, **p):
    return SVC(kernel=kernel, cache_size=2000, random_state=SEED, **p)


def main(data=None, which=("linear", "poly", "rbf", "sigmoid")):
    data = data or load_data()
    if "linear" in which:
        run_experiment("cls_svm_linear", "kernel", "classification",
                       lambda C: LinearSVC(C=C, max_iter=20000, random_state=SEED, dual="auto"),
                       {"C": [0.01, 0.1, 1.0, 10.0]}, data)
    for kernel, grid in KERNEL_GRIDS.items():
        if kernel in which:
            run_experiment(f"cls_svm_{kernel}", "kernel", "classification",
                           lambda kernel=kernel, **p: kernel_svm(kernel, **p), grid, data, cv_subsample=10000)


if __name__ == "__main__":
    import sys
    main(which=tuple(sys.argv[1:]) or ("linear", "poly", "rbf", "sigmoid"))
