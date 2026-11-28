# Job Salary Prediction: Phase III (comparison of supervised models)

CSCE 3602 / DSCI 3415 class project. Dataset: aijobs.net salary data, https://github.com/foorilla/ai-jobs-net-salaries
(same snapshot as Phase II, `data/raw/salaries_snapshot_2026-10-04.csv`; the pretrained job-title embeddings from
Phase II are in `data/raw/job_title_embeddings.csv`).

## How to run

Python 3.14, `pip install -r requirements.txt`, then from this folder:

```
python src/prep.py                         # dedup, one-hot encoding, 80/20 split, CV folds -> data/processed/
python src/run_all.py                      # every model script in src/models/ -> results/
python src/models/c12_svm.py rbf           # (the kernel SVMs are slow, they can also be run one at a time)
python src/analysis/a01_summary.py         # ranking by CV score, top 3 (the report uses the regression top 3)
python src/analysis/a02_ceiling_and_curves.py
python src/analysis/a03_top3.py            # variability and improvement experiments for the top 3
python src/analysis/a05_mlp_updates.py     # stochastic vs batch updates for the network
python src/analysis/a07_network_seeds.py   # course network vs ReLU/Adam network over 16 seeds, test accuracy per pass
python src/analysis/a08_serving.py         # model size, one-row prediction time, 2025 errors (for the choice of model)
python src/analysis/a04_figures.py         # figures/
python src/analysis/a06_tables.py          # tables/ (LaTeX, used by the report)
```

## Files

| Path | Content |
|---|---|
| `src/prep.py` | Data preparation (Phase II pipeline with the two fixes: duplicates removed, experience level one-hot) |
| `src/common.py` | Loading, 5-fold cross-validation grid search, refit on train, test metrics, saving results |
| `src/custom_models.py` | Sigmoid neural network, ID3 / C4.5 trees with reduced-error pruning, Bayesian network classifier |
| `src/models/r*.py` | One script per regression model (target: log salary) |
| `src/models/c*.py` | One script per classification model (target: 4 salary classes) |
| `src/models/r10_*.py`, `c14_*.py` | The neural networks beyond the course (ReLU, softmax, Adam, early stopping), for comparison |
| `src/analysis/` | Summary, ceiling and learning curve, top-3 analysis, figures, tables |
| `results/` | One JSON per model (grid, CV scores per setting, chosen setting, test metrics), test predictions |
| `report/` | Report source (`main.tex`) and PDF |

The test set (20%) is used once per model, after the setting has been chosen by cross-validation on the training set.
