"""Neural network classification (Lec 6-7): sigmoid hidden layer(s), one sigmoid output per class with
0/1 targets, squared error, backpropagation with stochastic updates (no softmax: not covered)."""
import _path  # noqa: F401
from common import load_data, run_experiment, SEED
from custom_models import SigmoidMLP


def main(data=None):
    data = data or load_data()
    run_experiment("cls_mlp", "neural", "classification",
                   lambda hidden, lr: SigmoidMLP("classification", hidden=hidden, lr=lr, epochs=20, mode="sgd", seed=SEED),
                   {"hidden": [(16,), (64,), (64, 32)], "lr": [0.05, 0.2]}, data)


if __name__ == "__main__":
    main()
