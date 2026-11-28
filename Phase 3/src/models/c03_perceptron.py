"""Perceptron (Lec 6), one-vs-rest: step activation, rule w <- w + eta (y - y') x, no regularisation."""
import _path  # noqa: F401
from sklearn.linear_model import Perceptron
from common import load_data, run_experiment, SEED


def main(data=None):
    data = data or load_data()
    run_experiment("cls_perceptron", "linear", "classification",
                   lambda eta0, epochs: Perceptron(penalty=None, eta0=eta0, max_iter=epochs, tol=None, random_state=SEED),
                   {"eta0": [0.01, 0.1, 1.0], "epochs": [5, 20, 50]}, data)


if __name__ == "__main__":
    main()
