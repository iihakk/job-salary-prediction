# Job Salary Prediction: Phase II (data preparation)

CSCE 3602 / DSCI 3415 class project. Abdulaziz Al-Haidary and Wahiba Elhimer.

Project repository: https://github.com/iihakk/job-salary-prediction

Dataset: aijobs.net salary data, https://github.com/foorilla/ai-jobs-net-salaries
(snapshot of `salaries.csv` downloaded on 4 October 2026, kept in `data/raw/`).

## Folders

| Path | Content |
|---|---|
| `report/` | Report source (`main.tex`, `references.bib`) and `main.pdf` |
| `src/preprocess.py` | Cleaning and pre-processing script: produces the final datasets |
| `src/title_embeddings.py` | Job-title embeddings (alternative to the one-hot title columns) |
| `notebooks/` | Analysis and checks, numbered in the order of the report |
| `cleaned_dataset/` | Dump of the cleaned dataset (copy of the final files in `data/processed/`) |
| `data/raw/` | Frozen snapshot of the original CSV |
| `data/processed/` | Output of the scripts, including the fitted parameters in `artifacts/` |
| `figures/`, `tables/` | Figures and tables written by the notebooks |
| `results_log.md` | Record of every result and decision, step by step |

## How to run

Python 3.12.

```
pip install -r requirements.txt
python src/preprocess.py          # cleaning, encoding, scaling, targets -> data/processed/
python src/title_embeddings.py    # job-title embeddings -> data/processed/job_title_embeddings.csv
```

`title_embeddings.py` downloads the pretrained model `all-MiniLM-L6-v2` (about 90 MB) the first time it runs.
The notebooks can then be run in order (01 to 13) from the `notebooks/` folder.

## Cleaned dataset

Development set = 2020 to 2024 (72,719 rows), test set = 2025 (78,726 rows). No rows were removed and the data was not rebalanced.

| File | Columns |
|---|---|
| `regression_dev.csv`, `regression_test.csv` | 154 features + `log_salary_in_usd` (target) + `salary_in_usd` (for reporting errors in dollars, not a feature) |
| `classification_dev.csv`, `classification_test.csv` | 154 features + `salary_class_id` (0 to 3) + `salary_class` (Low, Lower-middle, Upper-middle, High; edges at 100k, 150k, 200k USD) |
| `job_title_embeddings.csv` | one row per job title, 384 embedding values |

The 154 features are `work_year` and `experience_level` (min-max scaled to 0..1 with the development minimum and maximum) and 152 one-hot columns named `feature__category`.
To use the embedding instead of the one-hot title columns, call `title_embeddings.load_with_embeddings(task, split)`; it returns 423 feature columns.
