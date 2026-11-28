"""One trained model version ("bundle") and everything the server does with it for a request.

A bundle is the 5 networks plus what belongs to them: the encoding spec they were trained with, the errors they
made on rows they held out (for the range and the class chances), the titles they know, and a small sample of
training jobs used as the reference point of the explanation.
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import features as F
from .net import SalaryNet

FAR_TITLE = 0.5            # below this cosine similarity to every known title, the reply carries a warning
LOG_EDGES = np.log(F.CLASS_EDGES)


class Bundle:
    def __init__(self, nets, spec, errors, config, meta, titles, title_counts, title_vectors, background):
        self.nets, self.spec, self.config, self.meta = nets, spec, config, meta
        self.errors = np.sort(np.asarray(errors, dtype=float))
        self.q25, self.q75 = (float(v) for v in np.quantile(self.errors, [0.25, 0.75]))
        self.titles, self.title_counts, self.title_vectors = list(titles), np.asarray(title_counts), np.asarray(title_vectors)
        self.background = np.asarray(background, dtype=np.float32)
        self.groups = F.field_columns(spec)
        self.year = spec["year_max"]

    # ---------------- the model ----------------
    def predict_log(self, X):
        """Average of the networks: predicted log salary."""
        return np.mean([m.predict(X) for m in self.nets], axis=0)

    def class_chances(self, log_salary):
        """Add the usual errors to the estimate and count how often the result lands in each class."""
        below = [np.searchsorted(self.errors, edge - log_salary, side="left") / len(self.errors) for edge in LOG_EDGES]
        return np.diff([0.0] + below + [1.0])

    # ---------------- disk ----------------
    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save({"config": self.config, "n_in": int(self.background.shape[1]),
                    "nets": [{"state": m.net_.state_dict(), "t_mean": m.t_mean_, "t_std": m.t_std_, "seed": m.seed,
                              "epochs": m.epochs_} for m in self.nets]}, path / "networks.pt")
        np.savez_compressed(path / "arrays.npz", errors=self.errors, title_counts=self.title_counts,
                            title_vectors=self.title_vectors, background=self.background)
        json.dump({"spec": self.spec, "titles": self.titles}, open(path / "encoding.json", "w"), indent=1)
        json.dump(self.meta, open(path / "meta.json", "w"), indent=1)

    @staticmethod
    def load(path):
        path = Path(path)
        blob = torch.load(path / "networks.pt", weights_only=False)
        nets = []
        for n in blob["nets"]:
            m = SalaryNet(**blob["config"], seed=n["seed"])
            m.net_ = m._build(blob["n_in"])
            m.net_.load_state_dict(n["state"])
            m.net_.eval()
            m.t_mean_, m.t_std_, m.epochs_ = n["t_mean"], n["t_std"], n["epochs"]
            nets.append(m)
        a = np.load(path / "arrays.npz")
        enc = json.load(open(path / "encoding.json"))
        return Bundle(nets, enc["spec"], a["errors"], blob["config"], json.load(open(path / "meta.json")), enc["titles"],
                      a["title_counts"], a["title_vectors"], a["background"])


# ---------------- one request ----------------
def _vector(bundle, embedder, req):
    row = F.request_row(req, bundle.year)
    import pandas as pd
    x = np.concatenate([F.encode(pd.DataFrame([row]), bundle.spec)[0], embedder.vector(row["job_title"])]).astype(np.float32)
    return row, x


def _usd(log_salary):
    return int(round(float(np.exp(log_salary)), -3))


def explain(bundle, x, req):
    """How much each of the six fields moved the estimate, as exact Shapley values on log salary.

    Reference point: the average estimate over 64 training jobs (at the newest year). A field that is "not known yet"
    keeps the value of the reference jobs. With six fields all 64 subsets are evaluated, so nothing is sampled.
    """
    fields = F.FIELDS
    n, B = len(fields), bundle.background
    subsets = list(itertools.product([0, 1], repeat=n))
    rows = np.repeat(B[None, :, :], len(subsets), axis=0)                      # (64 subsets, 64 jobs, 427)
    rows[:, :, 0] = x[0]                                                       # the year of the request everywhere
    for s, mask in enumerate(subsets):
        for k, f in enumerate(fields):
            if mask[k]:
                rows[s][:, bundle.groups[f]] = x[bundle.groups[f]]
    value = bundle.predict_log(rows.reshape(-1, rows.shape[2])).reshape(len(subsets), -1).mean(axis=1)
    v = dict(zip(subsets, value))
    out = []
    for k, f in enumerate(fields):
        phi = 0.0
        for mask in subsets:
            if mask[k]:
                continue
            size = sum(mask)
            with_k = tuple(1 if j == k else m for j, m in enumerate(mask))
            phi += math.factorial(size) * math.factorial(n - size - 1) / math.factorial(n) * (v[with_k] - v[mask])
        out.append({"field": f, "value": req[f], "log_effect": round(float(phi), 4), "percent": round(float(np.expm1(phi) * 100), 1)})
    return {"reference_usd": _usd(v[tuple([0] * n)]), "fields": out}


def predict(bundle, embedder, req, with_explanation=True):
    row, x = _vector(bundle, embedder, req)
    log_salary = float(bundle.predict_log(x[None, :])[0])
    title_vec = x[bundle.groups["job_title"]]
    sims = bundle.title_vectors @ title_vec
    top = np.argsort(-sims)[:3]
    notes = F.grouped_notes(row, bundle.spec)
    if sims[top[0]] < FAR_TITLE:
        notes.append("this title is far from every title in the data, so the estimate mostly reflects the other five fields")
    chances = bundle.class_chances(log_salary)
    reply = {"salary_usd": _usd(log_salary),
             "range_usd": [_usd(log_salary + bundle.q25), _usd(log_salary + bundle.q75)],
             "salary_class": F.CLASS_NAMES[int(F.to_class([np.exp(log_salary)])[0])],
             "class_chances": {n: round(float(c), 2) for n, c in zip(F.CLASS_NAMES, chances)},
             "closest_titles": [[bundle.titles[i], round(float(sims[i]), 2)] for i in top],
             "notes": notes, "model_version": bundle.meta["version"]}
    if with_explanation:
        reply["explanation"] = explain(bundle, x, req)
    return reply, row, log_salary


def what_if(bundle, embedder, req, field):
    """The same job with every possible value of one field (one batch through the networks)."""
    if field == "country":
        codes = [c for c in bundle.spec["categories"]["employee_residence"] if c != "Other"]
        options = [F.COUNTRY_NAME[c] for c in codes if c in F.COUNTRY_NAME]
        if req["country"] not in options:
            options.append(req["country"])
    else:
        options = list(F.NAMES[field])
    import pandas as pd
    rows = pd.DataFrame([F.request_row({**req, field: o}, bundle.year) for o in options])
    X = np.hstack([F.encode(rows, bundle.spec), np.repeat(embedder.vector(req["job_title"])[None, :], len(rows), axis=0)])
    p = bundle.predict_log(X.astype(np.float32))
    out = [{"value": o, "salary_usd": _usd(v), "selected": o == req[field]} for o, v in zip(options, p)]
    return sorted(out, key=lambda r: -r["salary_usd"]) if field == "country" else out
