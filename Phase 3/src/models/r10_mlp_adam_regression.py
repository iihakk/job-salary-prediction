"""Neural network regression beyond the course scope, to compare with the sigmoid network in r08:
ReLU hidden layers, Adam on mini-batches of 256, L2 penalty (alpha), and early stopping on 10% of the
training fold. The target (log salary) is standardised, like in r08."""
import _path  # noqa: F401
from sklearn.compose import TransformedTargetRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from common import load_data, run_experiment, SEED


def make(hidden, alpha):
    net = MLPRegressor(hidden_layer_sizes=hidden, activation="relu", solver="adam", alpha=alpha, batch_size=256,
                       learning_rate_init=0.001, max_iter=200, early_stopping=True, n_iter_no_change=10, random_state=SEED)
    return TransformedTargetRegressor(regressor=net, transformer=StandardScaler())


def main(data=None):
    data = data or load_data()
    run_experiment("reg_mlp_adam", "neural", "regression", make,
                   {"hidden": [(64,), (128, 64), (256, 128)], "alpha": [0.0001, 0.01, 0.1]}, data)


if __name__ == "__main__":
    main()
