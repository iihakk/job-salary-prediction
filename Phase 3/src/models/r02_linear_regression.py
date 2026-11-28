"""Linear regression (Lec 4): least squares on all 175 one-hot / scaled columns.

The one-hot groups each sum to 1, so X^T X is singular and (X^T X)^-1 does not exist;
scikit-learn solves the same least-squares problem with the pseudo-inverse instead.
There is nothing to tune, so the grid only checks with and without the intercept.
"""
import _path  # noqa: F401
from sklearn.linear_model import LinearRegression
from common import load_data, run_experiment


def main(data=None):
    data = data or load_data()
    run_experiment("reg_linear_regression", "linear", "regression",
                   lambda fit_intercept: LinearRegression(fit_intercept=fit_intercept),
                   {"fit_intercept": [True, False]}, data)


if __name__ == "__main__":
    main()
