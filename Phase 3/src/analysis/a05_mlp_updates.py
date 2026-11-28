"""Lec 7: stochastic vs batch gradient descent for the chosen classification network.

Same architecture as the cross-validated best (results/cls_mlp.json). Stochastic: one update per row,
20 passes. Batch: one update per pass with the averaged gradient; it needs a larger learning rate and
many more passes. Writes results/mlp_updates.json (training error per pass, time, test accuracy).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, SEED, load_data  # noqa: E402
from custom_models import SigmoidMLP  # noqa: E402


def main():
    data = load_data()
    best = json.load(open(RESULTS / "cls_mlp.json"))["best_params"]
    hidden = tuple(best["hidden"])
    out = {"hidden": list(hidden)}
    for key, lr, epochs in [("sgd", best["lr"], 20), ("batch", 2.0, 600)]:
        t = time.time()
        m = SigmoidMLP("classification", hidden=hidden, lr=lr, epochs=epochs, mode=key, seed=SEED).fit(data["Xtr"], data["ytr_cls"])
        secs = time.time() - t
        acc = float(np.mean(m.predict(data["Xte"]) == data["yte_cls"]))
        out[key] = {"lr": lr, "epochs": epochs, "updates": epochs * (len(data["Xtr"]) if key == "sgd" else 1),
                    "seconds": round(secs, 1), "test_accuracy": acc, "loss": m.loss_curve_}
        print(key, lr, epochs, f"{secs:.0f}s", f"test acc {acc:.4f}", f"final loss {m.loss_curve_[-1]:.4f}", flush=True)
    with open(RESULTS / "mlp_updates.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
