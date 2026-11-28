"""Logistic regression (Lec 5), one-vs-rest: one binary sigmoid model per salary class, the class with
the highest probability wins. No regularisation (not covered in the course).

logistic_sgd: stochastic gradient ascent on the log-likelihood (Lec 5), learning rate and passes tuned.
logistic_exact: the same model solved to the maximum of the likelihood (quasi-Newton), as a check
that gradient ascent got there.
"""
import _path  # noqa: F401
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.multiclass import OneVsRestClassifier
from common import load_data, run_experiment, SEED


def main(data=None):
    data = data or load_data()
    run_experiment("cls_logistic_sgd", "linear", "classification",
                   lambda eta0, epochs: SGDClassifier(loss="log_loss", penalty=None, learning_rate="constant", eta0=eta0,
                                                      max_iter=epochs, tol=None, random_state=SEED),
                   {"eta0": [0.001, 0.01, 0.1], "epochs": [10, 50]}, data)
    run_experiment("cls_logistic_exact", "linear", "classification",
                   lambda: OneVsRestClassifier(LogisticRegression(penalty=None, max_iter=3000)), {}, data)


if __name__ == "__main__":
    main()
