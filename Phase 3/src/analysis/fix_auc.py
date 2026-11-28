"""Recompute the macro one-vs-rest AUC of finished classification runs from their saved test scores
(the first version of cls_metrics skipped models whose scores are not probabilities)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import PREDS, RESULTS, load_data, cls_metrics  # noqa: E402

y = load_data()["yte_cls"]
for f in sorted(RESULTS.glob("cls_*.json")):
    r = json.load(open(f))
    npz = np.load(PREDS / f"{r['name']}.npz")
    if "scores" not in npz:
        continue
    new = cls_metrics(y, npz["pred"], npz["scores"])
    old = r["test"].get("macro_auc")
    assert abs(new["accuracy"] - r["test"]["accuracy"]) < 1e-12
    r["test"]["macro_auc"] = new.get("macro_auc")
    json.dump(r, open(f, "w"), indent=1)
    print(f"{r['name']:28s} AUC {old} -> {new.get('macro_auc')}")
