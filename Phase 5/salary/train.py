"""Training of one model version from data rows (used for the first version and for every retraining).

The five networks differ only in their random start. Each one is trained in its own process, so a full retraining
takes a few seconds, and each process reports its progress per pass so the server can show it live.
"""
import json
import multiprocessing as mp
import tempfile
import time
from pathlib import Path

import numpy as np

from . import features as F
from .model import Bundle
from .net import SalaryNet

ROOT = Path(__file__).resolve().parent.parent
SEEDS = (0, 1, 2, 3, 4)
N_BACKGROUND = 64


def load_config():
    """The network settings: model/config.json (written after the grid search)."""
    return json.load(open(ROOT / "model" / "config.json"))


def _fit_one(args):
    xpath, ypath, cfg, seed, queue = args
    import torch
    torch.set_num_threads(1)
    X, y = np.load(xpath), np.load(ypath)

    def on_epoch(epoch, val):
        if queue is not None:
            queue.put({"seed": seed, "epoch": epoch, "val_loss": round(float(val), 5)})
    m = SalaryNet(**cfg, seed=seed).fit(X, y, on_epoch=on_epoch)
    held_out = y[m.val_idx_] - m.predict(X[m.val_idx_])           # errors on rows this network never trained on
    if queue is not None:
        queue.put({"seed": seed, "done": True, "epochs": m.epochs_})
    return {"seed": seed, "state": {k: v.numpy() for k, v in m.net_.state_dict().items()}, "t_mean": m.t_mean_,
            "t_std": m.t_std_, "epochs": m.epochs_, "errors": held_out}


def train_bundle(rows, embedder, config, version, seeds=SEEDS, on_progress=None, processes=True, extra_meta=None):
    """rows: DataFrame with the columns of features.ROW_COLUMNS. Returns a Bundle (not saved yet)."""
    import torch
    t0 = time.time()
    rows = rows.reset_index(drop=True)
    spec = F.build_spec(rows)
    X = F.matrix(rows, spec, embedder)
    y = np.log(rows["salary_in_usd"].to_numpy(float))
    with tempfile.TemporaryDirectory() as tmp:
        np.save(Path(tmp) / "X.npy", X)
        np.save(Path(tmp) / "y.npy", y)
        if processes:
            ctx = mp.get_context("spawn")
            with ctx.Manager() as manager:
                queue = manager.Queue() if on_progress else None
                with ctx.Pool(len(seeds)) as pool:
                    job = pool.map_async(_fit_one, [(str(Path(tmp) / "X.npy"), str(Path(tmp) / "y.npy"), config, s, queue) for s in seeds])
                    while not job.ready():
                        job.wait(0.15)
                        while queue is not None and not queue.empty():
                            on_progress(queue.get())
                    results = job.get()
                    while queue is not None and not queue.empty():
                        on_progress(queue.get())
        else:
            results = [_fit_one((str(Path(tmp) / "X.npy"), str(Path(tmp) / "y.npy"), config, s, None)) for s in seeds]
    nets = []
    for r in sorted(results, key=lambda r: r["seed"]):
        m = SalaryNet(**config, seed=r["seed"])
        m.net_ = m._build(X.shape[1])
        m.net_.load_state_dict({k: torch.from_numpy(v) for k, v in r["state"].items()})
        m.net_.eval()
        m.t_mean_, m.t_std_, m.epochs_ = r["t_mean"], r["t_std"], r["epochs"]
        nets.append(m)
    errors = np.concatenate([r["errors"] for r in sorted(results, key=lambda r: r["seed"])])
    counts = rows["job_title"].map(F.clean_title).value_counts()
    titles = list(counts.index)
    pick = np.random.default_rng(0).choice(len(rows), size=N_BACKGROUND, replace=False)
    meta = {"version": version, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": int(len(rows)),
            "known_titles": len(titles), "columns": int(X.shape[1]), "networks": len(nets),
            "weights_per_network": int(sum(p.numel() for p in nets[0].net_.parameters())),
            "epochs": [m.epochs_ for m in nets], "train_seconds": round(time.time() - t0, 1), **(extra_meta or {})}
    return Bundle(nets, spec, errors, config, meta, titles, counts.to_numpy(), embedder.vectors(titles), X[pick])


def evaluate(bundle, rows, embedder):
    """Scores of a bundle on rows with known salaries (the bundle's own encoding is used)."""
    if len(rows) == 0:
        return None
    X = F.matrix(rows, bundle.spec, embedder)
    return F.metrics(np.log(rows["salary_in_usd"].to_numpy(float)), bundle.predict_log(X))
