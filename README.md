# Job Salary Prediction

Class project for CSCE 3602 / DSCI 3415 (Fundamentals of Machine Learning), The American University in Cairo, Fall 2026.

Abdulaziz Al-Haidary and Wahiba Elhimer.

The project estimates the yearly salary (in USD) of an AI or data job from six facts about it: job title, experience
level, employment type, country of residence, work mode and company size. It ends as a model service with a web client
and a console client that keeps learning from the salaries people report.

Dataset: aijobs.net salary data, https://github.com/foorilla/ai-jobs-net-salaries (CC0), snapshot of 4 October 2026.

## Phases

| Folder | Phase | Content |
|---|---|---|
| `Phase 1/` | Proposal | Problem statement, datasets and planned approach |
| `Phase 2/` | Data preparation | Audit, cleaning, feature analysis, encoding and the prepared datasets |
| `Phase 3/` | Model comparison | 19 classification and 11 regression models compared with 5-fold cross-validation; regression chosen |
| `Phase 4/` | Design | Neural network experiments and the design of the model and of the client/server application |
| `Phase 5/` | Implementation | The model service (FastAPI), web and console clients, feedback and gated retraining, joint grid search |

Phases 2 to 5 each have a README with the commands to run them (for Phase 2 it is in `Phase 2/ML phase 2/`) and the
submitted report as a PDF in `submission/`. The Phase 1 proposal is the PDF in `Phase 1/`.

## Run the final application

```
cd "Phase 5"
pip install -r requirements.txt
python run_server.py                      # model service and web client on http://127.0.0.1:8000
python clients/console/salary_cli.py      # console client
python -m pytest tests -q                 # tests
```

The first start trains the first model version (about 20 seconds). See `Phase 5/README.md` for the API and the settings.

## Main results

| | R² on log salary |
|---|---|
| Random forest, one-hot inputs (Phase 3 choice), 5-fold CV | 0.406 |
| Average of 5 neural networks with title embeddings (Phase 4 design), 5-fold CV | 0.419 |
| Same after the joint grid search (Phase 5), 5-fold CV | 0.422 |
| Final model on the held-out test set | 0.421 |
