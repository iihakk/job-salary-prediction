"""Course network (sigmoid, per-row SGD) vs beyond-course network (ReLU, Adam, early stopping): refit each
with its chosen setting under 5 seeds and record the train and test score, so the spread can be compared.
Also records the test accuracy after every pass of the sigmoid classifier for two seeds (42, used in the
main run, and 0). Writes results/network_seeds.csv and results/network_passes.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS  # noqa: E402
from helpers import load_data, load_proto, with_seed  # noqa: E402
from sklearn.metrics import accuracy_score, r2_score  # noqa: E402

NETS = [("reg_mlp", "regression"), ("cls_mlp", "classification"), ("reg_mlp_adam", "regression"), ("cls_mlp_adam", "classification")]


def run(name, task, seed):
    data = load_data()
    m = with_seed(load_proto(name), seed)
    ytr = data["ytr_reg"] if task == "regression" else data["ytr_cls"]
    yte = data["yte_reg"] if task == "regression" else data["yte_cls"]
    m.fit(data["Xtr"], ytr)
    score = r2_score if task == "regression" else accuracy_score
    p = m.predict(data["Xte"])
    row = {"name": name, "task": task, "seed": seed, "train": score(ytr, m.predict(data["Xtr"])), "test": score(yte, p)}
    if task == "classification":
        row["upper_middle_recall"] = float(np.mean(p[yte == 2] == 2))
    return row


def passes(seed):
    data = load_data()
    m = with_seed(load_proto("cls_mlp"), seed)
    acc = []
    m.on_pass = lambda net: acc.append(accuracy_score(data["yte_cls"], net.predict(data["Xte"])))
    m.fit(data["Xtr"], data["ytr_cls"])
    return pd.DataFrame({"seed": seed, "pass": np.arange(1, len(acc) + 1), "test_accuracy": acc, "train_loss": m.loss_curve_})


SEEDS = list(range(15)) + [42]

if __name__ == "__main__":
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    traces = Parallel(n_jobs=2)(delayed(passes)(s) for s in [42, 0])
    pd.concat(traces).to_csv(RESULTS / "network_passes.csv", index=False)
    rows = Parallel(n_jobs=n_jobs)(delayed(run)(n, t, s) for n, t in NETS for s in SEEDS)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "network_seeds.csv", index=False)
    print(df.groupby("name")[["train", "test"]].agg(["mean", "std", "min", "max"]).round(4))
