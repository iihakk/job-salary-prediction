"""Neural network classification beyond the course scope, to compare with the sigmoid network in c13:
ReLU hidden layers, a softmax output trained with cross-entropy, Adam on mini-batches of 256, L2 penalty
(alpha), and early stopping on 10% of the training fold."""
import _path  # noqa: F401
from sklearn.neural_network import MLPClassifier
from common import load_data, run_experiment, SEED


def main(data=None):
    data = data or load_data()
    run_experiment("cls_mlp_adam", "neural", "classification",
                   lambda hidden, alpha: MLPClassifier(hidden_layer_sizes=hidden, activation="relu", solver="adam", alpha=alpha,
                                                       batch_size=256, learning_rate_init=0.001, max_iter=200,
                                                       early_stopping=True, n_iter_no_change=10, random_state=SEED),
                   {"hidden": [(64,), (128, 64), (256, 128)], "alpha": [0.0001, 0.01, 0.1]}, data)


if __name__ == "__main__":
    main()
