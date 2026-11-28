"""The kernel-SVM runs finished before run_experiment() saved the chosen setting, so rebuild the
unfitted models from results/<name>.json (same constructor arguments as in c12_svm.py / r09_svr.py)."""
import json
import sys
from pathlib import Path

import joblib
from sklearn.svm import SVC, SVR

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import RESULTS, SEED  # noqa: E402

for name in ["reg_svr_rbf", "cls_svm_poly", "cls_svm_rbf", "cls_svm_sigmoid"]:
    f = RESULTS / f"{name}.json"
    if not f.exists() or (RESULTS / "models" / f"{name}.pkl").exists():
        continue
    p = json.load(open(f))["best_params"]
    if name == "reg_svr_rbf":
        m = SVR(kernel="rbf", epsilon=0.1, cache_size=2000, **p)
    else:
        m = SVC(kernel=name.split("_")[-1], cache_size=2000, random_state=SEED, **p)
    joblib.dump(m, RESULTS / "models" / f"{name}.pkl")
    print("saved", name, m)
