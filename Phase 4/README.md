# Job Salary Prediction: Phase IV (model and application design)

CSCE 3602 / DSCI 3415 class project. The deliverable of this phase is the design document
(`submission/Phase4_Report.pdf`). The code here produced the experiments behind it and is not part of the submission.
It reads the Phase III data in place (`../Phase 3/data/`), so the rows, the 80/20 split and the 5 CV folds are identical.

## How to run

Python 3.13, `pip install -r requirements.txt`, then from this folder:

```
python src/study.py arch        # hidden layer sizes x activation functions (one-hot inputs)
python src/study.py actfair     # the three activations again, each with its own learning rate and weight decay
python src/study.py arch2       # the size sweep for sigmoid and tanh with those settings
python src/study.py loss        # loss functions and the dollar target
python src/study.py training    # weight decay, dropout, learning rate, batch size, optimiser
python src/study.py inputs      # title one-hot / embedding / both, recency weights
python src/study.py inputs2     # standardised embedding; size and dropout on the embedding inputs
python src/range.py             # salary range: fixed offsets vs learned quantiles
python src/unseen_titles.py     # titles held out of training, network and forest
python src/forest.py            # the Phase III forest re-scored fold by fold (one-hot and embedding inputs)
# results/design.json holds the design chosen from the stages above
python src/final.py cv          # the designed model (1, 3, 5, 10 networks) by 5-fold CV
python src/final.py test        # one score on the test set; size, speed, refit time, range factors
python src/final.py drift       # train on 2020-2024, test on 2025
python src/class_rule.py        # class of the estimate vs most likely class
python src/title_demo.py        # typed titles through the model; the example reply in the report
python src/tables.py            # tables/, report/numbers.tex, results/facts.json
python src/figures.py           # figures/
python src/prose.py             # report/Phase4_prose.txt (plain-text export of the report prose)
```

The report is built with `tectonic -X compile main.tex` inside `report/`.

## Files

| Path | Content |
|---|---|
| `src/net.py` | The network (PyTorch): sizes, activation, loss, target, optimiser, early stopping, seed averaging |
| `src/data.py` | Phase III data loader, input variants (one-hot, title embedding), metrics |
| `src/study.py` | The network experiments, 5-fold CV with 3 seeds per fold |
| `src/final.py` | CV, test and 2025 scores of the designed model |
| `results/` | One CSV per stage (`*_runs.csv` has every fit), `design.json`, `final_*.json`, `facts.json` |
| `report/` | Report source, diagrams (`fig_*.tex`), prose export |

The test set is scored once, by `final.py test`, after every choice was made by cross-validation.
