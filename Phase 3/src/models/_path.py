#lets the model scripts (and the parallel worker processes) import common.py and custom_models.py from src/
import os
import sys
from pathlib import Path
SRC = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, SRC)
os.environ["PYTHONPATH"] = SRC + os.pathsep + os.environ.get("PYTHONPATH", "")
