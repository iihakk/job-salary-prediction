"""Neural network regression (Lec 6-7): sigmoid hidden layer(s), one identity output, squared error,
stochastic gradient descent (one update per sample), 20 passes over the data."""
import _path  # noqa: F401
from common import load_data, run_experiment, SEED
from custom_models import SigmoidMLP


def main(data=None):
    data = data or load_data()
    run_experiment("reg_mlp", "neural", "regression",
                   lambda hidden, lr: SigmoidMLP("regression", hidden=hidden, lr=lr, epochs=20, mode="sgd", seed=SEED),
                   {"hidden": [(16,), (64,), (64, 32)], "lr": [0.01, 0.05]}, data)


if __name__ == "__main__":
    main()
