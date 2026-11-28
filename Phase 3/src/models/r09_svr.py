"""Support vector regression (Lec 12). Linear SVR is tuned on the full training set; the RBF kernel
is tuned on a stratified 10,000-row subsample because kernel SVM training time grows much faster
than the number of rows (Lec 12 cons), then the best setting is refit on all 57,530 rows."""
import _path  # noqa: F401
from sklearn.svm import SVR, LinearSVR
from common import load_data, run_experiment, SEED


def main(data=None, which=("linear", "rbf")):
    data = data or load_data()
    if "linear" in which:
        run_experiment("reg_svr_linear", "kernel", "regression",
                       lambda C, epsilon: LinearSVR(C=C, epsilon=epsilon, max_iter=20000, random_state=SEED, dual="auto"),
                       {"C": [0.01, 0.1, 1.0], "epsilon": [0.0, 0.1]}, data)
    if "rbf" in which:
        run_experiment("reg_svr_rbf", "kernel", "regression",
                       lambda C, gamma: SVR(kernel="rbf", C=C, gamma=gamma, epsilon=0.1, cache_size=2000),
                       {"C": [0.3, 1.0, 3.0], "gamma": ["scale", 0.05]}, data, cv_subsample=10000)


if __name__ == "__main__":
    import sys
    main(which=tuple(sys.argv[1:]) or ("linear", "rbf"))
