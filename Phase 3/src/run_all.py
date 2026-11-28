"""Runs every model script in order (the kernel SVMs take the longest, so they can also be run alone:
python src/models/c12_svm.py rbf). Results go to results/*.json, test predictions to results/preds/.

Usage: python src/run_all.py            (all models)
       python src/run_all.py r02 c10    (only the scripts whose names start with these)
"""
import importlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "models"))
import _path  # noqa: E402,F401
from common import load_data  # noqa: E402

MODELS = sorted(p.stem for p in (Path(__file__).resolve().parent / "models").glob("[rc][0-9][0-9]_*.py"))

if __name__ == "__main__":
    wanted = sys.argv[1:]
    data = load_data()
    for name in MODELS:
        if wanted and not any(name.startswith(w) for w in wanted):
            continue
        t = time.time()
        importlib.import_module(name).main(data)
        print(f"  [{name} done in {time.time() - t:.0f}s]", flush=True)
