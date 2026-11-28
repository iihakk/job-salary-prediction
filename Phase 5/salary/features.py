"""Preprocessing shared by training and by the server (one place, so the two cannot drift apart).

A job is described by six fields typed by a person. They become 427 numbers:
  1 number     the year, scaled to 0..1 over the years of the training rows (requests use the newest year)
  42 numbers   one-hot codes of experience level, employment type, country, work mode and company size
  384 numbers  the text embedding of the job title (all-MiniLM-L6-v2, see embed.py)
A country or an employment type gets its own column once it has 30 training rows; the others share "Other".
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CLASS_EDGES = np.array([100_000.0, 150_000.0, 200_000.0])
CLASS_NAMES = ["Low", "Lower-middle", "Upper-middle", "High"]
MIN_ROWS = 30
N_TITLE = 384

#names shown to people -> codes of the dataset
NAMES = {"experience_level": {"Entry": "EN", "Mid": "MI", "Senior": "SE", "Executive": "EX"},
         "employment_type": {"Full-time": "FT", "Part-time": "PT", "Contract": "CT", "Freelance": "FL"},
         "work_mode": {"On-site": "0", "Hybrid": "50", "Remote": "100"},
         "company_size": {"Small": "S", "Medium": "M", "Large": "L"}}
COUNTRIES = json.load(open(DATA / "countries.json", encoding="utf-8"))          # "Egypt" -> "EG"
COUNTRY_NAME = {code: name for name, code in COUNTRIES.items()}
FIELDS = ["job_title", "experience_level", "employment_type", "country", "work_mode", "company_size"]
FIELD_TO_COLUMN = {"experience_level": "experience_level", "employment_type": "employment_type",
                   "country": "employee_residence", "work_mode": "remote_ratio", "company_size": "company_size"}
ORDER = ["experience_level", "employment_type", "employee_residence", "remote_ratio", "company_size"]
FIXED = {"experience_level": ["EN", "MI", "SE", "EX"], "remote_ratio": ["0", "50", "100"], "company_size": ["S", "M", "L"]}
ROW_COLUMNS = ["work_year", "experience_level", "employment_type", "job_title", "employee_residence", "remote_ratio",
               "company_size", "salary_in_usd"]


def load_rows(name):
    return pd.read_csv(DATA / f"{name}.csv", keep_default_na=False, dtype={"remote_ratio": str})


def clean_title(title):
    return " ".join(str(title).split())


def build_spec(rows):
    """The encoding of one model version: year range and the list of columns. Rebuilt at every retraining."""
    cats = {}
    for col in ORDER:
        if col in FIXED:
            cats[col] = FIXED[col]
        else:
            counts = rows[col].astype(str).value_counts()
            cats[col] = sorted(counts[counts >= MIN_ROWS].index) + ["Other"]
    return {"year_min": int(rows["work_year"].min()), "year_max": int(rows["work_year"].max()), "min_rows": MIN_ROWS,
            "categories": cats, "columns": ["work_year"] + [f"{c}__{v}" for c in ORDER for v in cats[c]]}


def encode(rows, spec):
    """The 43 non-title numbers of every row."""
    cols = spec["columns"]
    idx = {c: i for i, c in enumerate(cols)}
    X = np.zeros((len(rows), len(cols)), dtype=np.float32)
    X[:, 0] = (rows["work_year"].to_numpy(float) - spec["year_min"]) / (spec["year_max"] - spec["year_min"])
    for col in ORDER:
        known = set(spec["categories"][col])
        j = [idx[f"{col}__{v}"] if v in known else idx[f"{col}__Other"] for v in rows[col].astype(str)]
        X[np.arange(len(rows)), j] = 1.0
    return X


def matrix(rows, spec, embedder):
    """All 427 numbers of every row."""
    return np.hstack([encode(rows, spec), embedder.vectors(rows["job_title"])]).astype(np.float32)


def field_columns(spec):
    """Which of the 427 positions belong to each of the six fields (used for the explanation and the what-if)."""
    cols = spec["columns"]
    out = {"job_title": list(range(len(cols), len(cols) + N_TITLE))}
    for field, col in FIELD_TO_COLUMN.items():
        out[field] = [i for i, c in enumerate(cols) if c.startswith(col + "__")]
    return out


def request_row(req, year):
    """A validated request (names as shown to people) as one data row (dataset codes)."""
    return {"work_year": year, "experience_level": NAMES["experience_level"][req["experience_level"]],
            "employment_type": NAMES["employment_type"][req["employment_type"]], "job_title": clean_title(req["job_title"]),
            "employee_residence": COUNTRIES[req["country"]], "remote_ratio": NAMES["work_mode"][req["work_mode"]],
            "company_size": NAMES["company_size"][req["company_size"]]}


def grouped_notes(row, spec):
    notes = []
    if row["employee_residence"] not in spec["categories"]["employee_residence"]:
        notes.append(f"{COUNTRY_NAME.get(row['employee_residence'], row['employee_residence'])} has fewer than {spec['min_rows']} rows in the data, so it is grouped with other countries")
    if row["employment_type"] not in spec["categories"]["employment_type"]:
        notes.append("this employment type is rare in the data, so it is grouped with other types")
    return notes


def to_class(usd):
    return np.searchsorted(CLASS_EDGES, np.asarray(usd, dtype=float), side="right")


def metrics(y_log, p_log):
    """Same scores as in Phases III and IV: R^2 on log salary, errors in dollars, class of the estimate."""
    y_log, p_log = np.asarray(y_log, dtype=float), np.asarray(p_log, dtype=float)
    usd, p_usd = np.exp(y_log), np.exp(p_log)
    c, cp = to_class(np.round(usd)), to_class(p_usd)
    ss_res, ss_tot = np.sum((y_log - p_log) ** 2), np.sum((y_log - y_log.mean()) ** 2)
    return {"r2": float(1 - ss_res / ss_tot), "rmse_usd": float(np.sqrt(np.mean((usd - p_usd) ** 2))),
            "mae_usd": float(np.mean(np.abs(usd - p_usd))), "median_abs_usd": float(np.median(np.abs(usd - p_usd))),
            "class_accuracy": float(np.mean(c == cp)), "within_one_class": float(np.mean(np.abs(c - cp) <= 1)),
            "rows": int(len(y_log))}
