"""Final preprocessing pipeline for Phase II (Job Salary Prediction).

Pipeline order (leakage-safe):
  1. Load frozen snapshot from data/raw/ and verify its checksum
  2. Row-level cleaning only (fixed title spelling map; no rows removed)
  3. Time-based split (development: 2020-2024, test: 2025)
  4. Fit category lists on DEVELOPMENT data only
  5. Encode development and test with the same fitted lists
  6. Fit a min-max scaler on the numeric/ordinal columns of DEVELOPMENT data only
  7. Apply the same scaler to development and test (one-hot columns are already 0/1)
  8. Build targets: log(salary_in_usd) for regression; salary_class from the fixed class edges
  9. Export final regression/classification datasets (dev 2020-2024, test 2025), the unscaled
     encoded data, and all fitted parameters (encoding spec, scaler, class bins, manifest)
Every decision implemented here is explained in the report.

Usage: python src/preprocess.py
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT = ROOT / "data/raw/salaries_snapshot_2026-10-04.csv"
SNAPSHOT_SHA256 = "ceea75a58f85f2a8ecb805648b693c9fc541a80a6c3bf7121b53f9ecf6198f03"
PROCESSED = ROOT / "data/processed"
ARTIFACTS = PROCESSED / "artifacts"

TARGET = "salary_in_usd"
FEATURES = ["work_year", "experience_level", "employment_type", "job_title",
            "employee_residence", "remote_ratio", "company_size"]           #final features (report section 6.1)
DROPPED = ["salary", "salary_currency", "company_location"]               #dropped: leakage and redundancy

# two titles have an "&" spelling of an existing title (3 rows in total)
TITLE_SPELLING_MAP = {
    "BI & Data Analyst": "BI Data Analyst",
    "Data & Analytics Specialist": "Data Analytics Specialist",
}

# encoding plan
ORDINAL = {"experience_level": ["EN", "MI", "SE", "EX"]}                   #EN=0 < MI=1 < SE=2 < EX=3
NUMERIC = ["work_year"]                                                    #kept as number
ONEHOT_FIXED = {"remote_ratio": [0, 50, 100],                              #all valid values, non-monotonic
                "company_size": ["S", "M", "L"]}                           # M/L order not monotonic in dev
ONEHOT_FREQ = ["employment_type", "job_title", "employee_residence"]       #learned lists + "Other"
MIN_FREQUENCY = 30                                                         # min development rows per kept category
OTHER = "Other"

#scaling plan: min-max on the two numeric/ordinal columns (bounded, discrete, not bell-shaped);
#one-hot 0/1 columns stay unchanged, so every feature column ends up on the same [0, 1] scale
SCALE_COLUMNS = ["work_year", "experience_level"]

#classification target: round thresholds fixed on development data, intervals [a, b)
CLASS_EDGES = [100_000, 150_000, 200_000]
CLASS_NAMES = ["Low", "Lower-middle", "Upper-middle", "High"]
REG_TARGET = "log_salary_in_usd"
CLS_TARGET_ID, CLS_TARGET = "salary_class_id", "salary_class"


def load_snapshot(path=SNAPSHOT):
    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if sha != SNAPSHOT_SHA256:
        raise ValueError(f"Snapshot checksum mismatch: {sha}")
    # 'NA' is Namibia's ISO code, so only empty cells are treated as missing
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def clean_rows(df):
    """Row-level fixes only. Returns the cleaned frame and the number of rows changed."""
    df = df.copy()
    changed = df["job_title"].isin(TITLE_SPELLING_MAP)
    df["job_title"] = df["job_title"].replace(TITLE_SPELLING_MAP)
    return df, int(changed.sum())


def split_by_year(df):
    dev = df[df["work_year"] <= 2024].reset_index(drop=True)
    test = df[df["work_year"] == 2025].reset_index(drop=True)
    return dev, test


def fit_encoding(dev):
    """Learn category lists from development data only."""
    spec = {"min_frequency": MIN_FREQUENCY, "other_label": OTHER,
            "ordinal": ORDINAL, "numeric": NUMERIC, "onehot": {}}
    for col, cats in ONEHOT_FIXED.items():
        spec["onehot"][col] = {"categories": list(cats), "has_other": False}
    for col in ONEHOT_FREQ:
        counts = dev[col].value_counts()
        kept = sorted(counts[counts >= MIN_FREQUENCY].index.tolist())
        spec["onehot"][col] = {"categories": kept, "has_other": True,
                               "dev_rows_mapped_to_other": int((~dev[col].isin(kept)).sum()),
                               "dev_categories_mapped_to_other": int((counts < MIN_FREQUENCY).sum())}
    return spec


def encode(df, spec):
    """Apply a fitted spec. Unseen or rare categories go to 'Other'; nothing is re-fitted."""
    out = {}
    for col in spec["numeric"]:
        out[col] = df[col].astype(int)
    for col, order in spec["ordinal"].items():
        unknown = ~df[col].isin(order)
        if unknown.any():
            raise ValueError(f"{col}: unexpected values {df.loc[unknown, col].unique()}")
        out[col] = df[col].map({v: i for i, v in enumerate(order)}).astype(int)
    for col, info in spec["onehot"].items():
        cats = info["categories"]
        values = df[col].where(df[col].isin(cats), OTHER) if info["has_other"] else df[col]
        if not info["has_other"] and (~df[col].isin(cats)).any():
            raise ValueError(f"{col}: unexpected values {df.loc[~df[col].isin(cats), col].unique()}")
        for c in cats + ([OTHER] if info["has_other"] else []):
            out[f"{col}__{c}"] = (values == c).astype(np.int8)
    return pd.DataFrame(out, index=df.index)


def fit_scaler(X_dev):
    """MinMaxScaler fitted on development data only. Returns its parameters as a dict."""
    scaler = MinMaxScaler().fit(X_dev[SCALE_COLUMNS])
    return {"scaler": "sklearn.preprocessing.MinMaxScaler (feature_range=(0, 1))",
            "columns": SCALE_COLUMNS,
            "min": dict(zip(SCALE_COLUMNS, scaler.data_min_.tolist())),
            "max": dict(zip(SCALE_COLUMNS, scaler.data_max_.tolist())),
            "n_samples_seen": int(scaler.n_samples_seen_),
            "fitted_on": "development data, work_year 2020-2024",
            "not_scaled": "all one-hot columns (already 0/1)"}


def apply_scaler(X, params):
    """(x - dev min) / (dev max - dev min) for the scaled columns; every other column is returned unchanged."""
    X = X.copy()
    for col in params["columns"]:
        X[col] = (X[col] - params["min"][col]) / (params["max"][col] - params["min"][col])
    return X


def make_targets(df):
    """Regression target log(salary_in_usd) and the salary class ([a, b) intervals)."""
    y = df[TARGET].astype(float)
    class_id = np.searchsorted(np.asarray(CLASS_EDGES, dtype=float), y.values, side="right")
    return pd.DataFrame({REG_TARGET: np.log(y),
                         CLS_TARGET_ID: class_id.astype(int),
                         CLS_TARGET: np.asarray(CLASS_NAMES)[class_id]}, index=df.index)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    raw = load_snapshot()
    clean, n_title_fixed = clean_rows(raw)
    dev, test = split_by_year(clean)

    spec = fit_encoding(dev)
    spec["title_spelling_map"] = TITLE_SPELLING_MAP
    spec["rows_with_title_spelling_fixed"] = n_title_fixed
    spec["features"] = FEATURES
    spec["dropped_columns"] = DROPPED
    spec["snapshot_sha256"] = SNAPSHOT_SHA256
    spec["fitted_on"] = "development data, work_year 2020-2024"

    X_dev, X_test = encode(dev, spec), encode(test, spec)
    assert list(X_dev.columns) == list(X_test.columns)
    spec["encoded_columns"] = list(X_dev.columns)

    scaler_params = fit_scaler(X_dev)
    X_dev_scaled, X_test_scaled = apply_scaler(X_dev, scaler_params), apply_scaler(X_test, scaler_params)

    with open(ARTIFACTS / "encoding_spec.json", "w") as f:
        json.dump(spec, f, indent=2)
    with open(ARTIFACTS / "scaler_params.json", "w") as f:
        json.dump(scaler_params, f, indent=2)
    X_dev.assign(**{TARGET: dev[TARGET]}).to_csv(PROCESSED / "encoded_dev_unscaled.csv", index=False)
    X_test.assign(**{TARGET: test[TARGET]}).to_csv(PROCESSED / "encoded_test_unscaled.csv", index=False)
    print(f"Encoded dev {X_dev.shape}, test {X_test.shape}; title spelling fixed in {n_title_fixed} rows")

    #final datasets (scaled features + targets)
    t_dev, t_test = make_targets(dev), make_targets(test)
    outputs = {}
    for split, Xs, t, src in [("dev", X_dev_scaled, t_dev, dev), ("test", X_test_scaled, t_test, test)]:
        reg = Xs.assign(**{REG_TARGET: t[REG_TARGET], TARGET: src[TARGET]})      #salary_in_usd: reporting only
        cls = Xs.assign(**{CLS_TARGET_ID: t[CLS_TARGET_ID], CLS_TARGET: t[CLS_TARGET]})
        for name, frame in [(f"regression_{split}.csv", reg), (f"classification_{split}.csv", cls)]:
            frame.to_csv(PROCESSED / name, index=False)
            outputs[name] = {"rows": len(frame), "columns": frame.shape[1]}

    with open(ARTIFACTS / "class_bins.json", "w") as f:
        json.dump({"strategy": "domain-based (round thresholds)", "inner_edges_usd": CLASS_EDGES,
                   "interval_rule": "[a, b) left-closed; outer edges -inf / +inf",
                   "class_ids": list(range(len(CLASS_NAMES))), "class_names": CLASS_NAMES,
                   "chosen_on": "development data, work_year 2020-2024"}, f, indent=2)
    for name in outputs:
        outputs[name]["sha256"] = sha256(PROCESSED / name)
    manifest = {"snapshot": SNAPSHOT.name, "snapshot_sha256": SNAPSHOT_SHA256,
                "development_years": "2020-2024", "test_year": "2025",
                "feature_columns": list(X_dev_scaled.columns),
                "regression_targets": [REG_TARGET], "classification_targets": [CLS_TARGET_ID, CLS_TARGET],
                "reporting_only_columns": [TARGET],
                "files": outputs,
                "unscaled_files": ["encoded_dev_unscaled.csv", "encoded_test_unscaled.csv"]}
    with open(ARTIFACTS / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print("Final datasets:", {k: (v["rows"], v["columns"]) for k, v in outputs.items()})
    return dev, test, X_dev, X_test, spec, X_dev_scaled, X_test_scaled, scaler_params


if __name__ == "__main__":
    main()
