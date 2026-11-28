"""Phase III data preparation (Job Salary Prediction).

Same aijobs.net snapshot as Phase II, with the two changes asked for in the Phase II feedback:
  1. exact duplicate rows are removed (151,445 -> 71,913 rows)
  2. experience_level is one-hot encoded (no label / ordinal codes anywhere)

Steps:
  1. load the frozen snapshot and check its checksum
  2. fix the two "&" title spellings, drop exact duplicates (all 11 columns)
  3. mark the (higher, lower) salary pairs (same job, consecutive rows)
  4. targets: log(salary_in_usd) and the 4 salary classes (edges 100k / 150k / 200k)
  5. stratified random split 80 / 20 (train / test) and 5 stratified CV folds on train
  6. fit the category lists and the work_year min-max on TRAIN only, then encode both sets
Outputs go to data/processed/.

Usage: python src/prep.py
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/salaries_snapshot_2026-10-04.csv"
RAW_SHA256 = "ceea75a58f85f2a8ecb805648b693c9fc541a80a6c3bf7121b53f9ecf6198f03"
OUT = ROOT / "data/processed"
SEED = 42

TITLE_SPELLING_MAP = {"BI & Data Analyst": "BI Data Analyst",
                      "Data & Analytics Specialist": "Data Analytics Specialist"}
#features kept in Phase II (salary, salary_currency = leakage, company_location = redundant)
CATEGORICAL = ["experience_level", "employment_type", "job_title", "employee_residence",
               "remote_ratio", "company_size"]
FIXED_LISTS = {"experience_level": ["EN", "MI", "SE", "EX"],      #one-hot now (Phase II feedback)
               "remote_ratio": ["0", "50", "100"],
               "company_size": ["S", "M", "L"]}
MIN_FREQUENCY = 30          # rarer categories (in train) go to "Other"
OTHER = "Other"
CLASS_EDGES = [100_000, 150_000, 200_000]
CLASS_NAMES = ["Low", "Lower-middle", "Upper-middle", "High"]


def load_raw():
    sha = hashlib.sha256(RAW.read_bytes()).hexdigest()
    if sha != RAW_SHA256:
        raise ValueError(f"snapshot checksum mismatch: {sha}")
    #'NA' is Namibia, so only empty cells count as missing
    df = pd.read_csv(RAW, keep_default_na=False, na_values=[""])
    df["job_title"] = df["job_title"].replace(TITLE_SPELLING_MAP)
    df["remote_ratio"] = df["remote_ratio"].astype(str)
    return df


def mark_pairs(df):
    """pair_id for rows that come as (higher, lower) salary with identical job attributes."""
    cols = ["work_year"] + CATEGORICAL + ["company_location"]
    same_next = (df[cols].shift(-1) == df[cols]).all(axis=1) & (df["salary_in_usd"].shift(-1) < df["salary_in_usd"])
    pair_id = np.full(len(df), -1)
    i, k = 0, 0
    flags = same_next.to_numpy()
    while i < len(df) - 1:
        if flags[i]:
            pair_id[i] = pair_id[i + 1] = k
            k += 1
            i += 2
        else:
            i += 1
    return pair_id


def salary_class(usd):
    return np.searchsorted(np.asarray(CLASS_EDGES, dtype=float), np.asarray(usd, dtype=float), side="right")


def fit_categories(train):
    cats = {}
    for col in CATEGORICAL:
        if col in FIXED_LISTS:
            cats[col] = list(FIXED_LISTS[col])
        else:
            counts = train[col].value_counts()
            cats[col] = sorted(counts[counts >= MIN_FREQUENCY].index.tolist()) + [OTHER]
    return cats


def group_rare(frame, cats):
    out = frame.copy()
    for col in CATEGORICAL:
        known = set(cats[col])
        if OTHER in known:
            out[col] = out[col].where(out[col].isin(known), OTHER)
        elif (~out[col].isin(known)).any():
            raise ValueError(f"{col}: unexpected values")
    return out


def one_hot(frame, cats, year_min, year_max):
    cols = {"work_year": (frame["work_year"] - year_min) / (year_max - year_min)}
    for col in CATEGORICAL:
        for c in cats[col]:
            cols[f"{col}__{c}"] = (frame[col] == c).astype(np.float32)
    return pd.DataFrame(cols, index=frame.index).astype(np.float32)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    n_raw = len(raw)
    df = raw.drop_duplicates().reset_index(drop=True)
    n_dup = n_raw - len(df)
    df["pair_id"] = mark_pairs(df)
    df["row_id"] = np.arange(len(df))
    df["log_salary"] = np.log(df["salary_in_usd"].astype(float))
    df["salary_class"] = salary_class(df["salary_in_usd"])
    print(f"raw rows {n_raw}, exact duplicates removed {n_dup}, unique rows {len(df)}")
    print(f"rows that belong to a (higher, lower) pair: {(df.pair_id >= 0).mean():.3f}")

    tr_idx, te_idx = train_test_split(df.index, test_size=0.2, stratify=df["salary_class"], random_state=SEED)
    train, test = df.loc[np.sort(tr_idx)].reset_index(drop=True), df.loc[np.sort(te_idx)].reset_index(drop=True)
    folds = np.zeros(len(train), dtype=int)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(train, train["salary_class"])):
        folds[va] = k
    train["fold"] = folds
    test["fold"] = -1

    cats = fit_categories(train)
    year_min, year_max = int(train.work_year.min()), int(train.work_year.max())
    keep = ["row_id", "fold", "pair_id", "work_year"] + CATEGORICAL + ["salary_in_usd", "log_salary", "salary_class"]
    for name, part in [("train", train), ("test", test)]:
        grouped = group_rare(part, cats)
        grouped = grouped.assign(job_title_full=part["job_title"])        #original title, for the embeddings
        grouped[keep + ["job_title_full"]].to_csv(OUT / f"{name}_categorical.csv", index=False)
        one_hot(grouped, cats, year_min, year_max).to_csv(OUT / f"{name}_onehot.csv", index=False)

    spec = {"snapshot_sha256": RAW_SHA256, "raw_rows": n_raw, "duplicates_removed": n_dup, "unique_rows": len(df),
            "train_rows": len(train), "test_rows": len(test), "split": "stratified random 80/20, seed 42",
            "cv": "5 stratified folds on train, seed 42", "categories": cats, "min_frequency": MIN_FREQUENCY,
            "work_year_minmax": [year_min, year_max], "class_edges_usd": CLASS_EDGES, "class_names": CLASS_NAMES,
            "n_onehot_columns": int(one_hot(group_rare(train.head(2), cats), cats, year_min, year_max).shape[1]),
            "pairs": int((df.pair_id >= 0).sum() // 2), "rows_in_pairs_share": round(float((df.pair_id >= 0).mean()), 4),
            "class_share_train": train.salary_class.value_counts(normalize=True).sort_index().round(4).tolist(),
            "class_share_test": test.salary_class.value_counts(normalize=True).sort_index().round(4).tolist()}
    with open(OUT / "prep_spec.json", "w") as f:
        json.dump(spec, f, indent=2)
    #full deduplicated table (all years) for the drift and merged-pairs checks
    df.to_csv(OUT / "dedup_all.csv", index=False)
    print(json.dumps({k: v for k, v in spec.items() if k != "categories"}, indent=1))


if __name__ == "__main__":
    main()
