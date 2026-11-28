# Job Salary Prediction: Phase V (model service and client applications)

CSCE 3602 / DSCI 3415 class project. A neural network that estimates the yearly salary of an AI or data job runs as a
backend service; a web client and a console client talk to it only through its REST API. People can report the actual
salary, and the service retrains itself on a schedule and replaces the model only if the new one passes a gate.

## Run it

Python 3.13.

```
pip install -r requirements.txt
python run_server.py                      # model service + web client on http://127.0.0.1:8000  (API reference: /docs)
python clients/console/salary_cli.py      # console client (standard library only)
python -m pytest tests -q                 # the three tests of the Phase IV plan
```

The first start trains version 1 (about 20 seconds) and stores it in `registry/`. The title embedding model
(all-MiniLM-L6-v2, 91 MB) is downloaded by `sentence-transformers` the first time if it is not on the machine.

Settings are environment variables: `PORT`, `ADMIN_TOKEN` (default `admin-demo`), `RETRAIN_EVERY_S` (default 86400:
every day at midnight), `MIN_NEW_FEEDBACK` (default 100). For the demo: `RETRAIN_EVERY_S=20 python run_server.py`.

## What is where

| Path | Content |
|---|---|
| `salary/features.py` | Preprocessing shared by training and by the server: six typed fields to 427 numbers |
| `salary/embed.py` | Job title to 384 numbers with the pretrained sentence model, with a cache |
| `salary/net.py` | The network (PyTorch), the Phase IV file plus a progress callback |
| `salary/train.py` | Trains one model version: five networks, one process each |
| `salary/model.py` | A model version in memory and on disk; estimate, range, class chances, explanation, what-if |
| `salary/parse.py` | Reads the six fields out of a pasted job post |
| `salary/registry.py` | Model registry: one folder per version and a pointer to the served one |
| `salary/store.py` | SQLite: predictions, feedback, retraining runs |
| `server/app.py` | The API (FastAPI), the scheduler, the retraining job with its gate, the live event stream, the demo simulator |
| `clients/web/` | Web client (HTML, CSS, JavaScript, no build step), served by the same process at `/` |
| `clients/console/salary_cli.py` | Console client |
| `model/grid_search.py` | Joint grid search over five network settings (Phase IV feedback); results in `results/` |
| `model/config.json` | The network settings the service trains with |
| `model/prepare_data.py` | Built the files in `data/` from the Phase III data (already run) |
| `data/` | Training rows, test rows (gate rows and replay rows), cached title vectors, country names |
| `tests/test_service.py` | Same encoding, API with valid and invalid requests, retraining gate |
| `demo/` | `scenarios.py` (records the three feedback runs of the report), `record_demo.py` (records the video), `restart.sh` |
| `report/` | The report (LaTeX); `make_numbers.py` writes its numbers from `results/` |

## API

| Endpoint | Purpose |
|---|---|
| `GET /options` | The lists for the form |
| `POST /predict` | Six fields in; salary, range, class, class chances, closest titles, explanation, notes, prediction id out |
| `POST /feedback` | Prediction id and actual salary in; stored as a new labelled row |
| `GET /health` | Served version, its scores, feedback counts, schedule |
| `POST /retrain` | Start a retraining now (header `X-Admin-Token`) |
| `POST /whatif` | The same job with every value of one field |
| `POST /parse` | A pasted job post in, the six fields out (keyword rules, and the title by embedding similarity) |
| `GET /versions` | Every model version with its gate result, and the retraining runs |
| `GET /events` | Live stream of feedback counts, training progress and gate decisions (server-sent events) |
| `GET /events/poll` | The same events as plain JSON, for a client behind a proxy that holds streams back (the web client switches to it by itself) |
| `POST /demo/simulate`, `POST /demo/reset` | Feedback simulator and reset for the demo (admin token) |

```
curl -X POST http://127.0.0.1:8000/predict -H 'content-type: application/json' -d '{"job_title": "Senior ML Engineer",
  "experience_level": "Senior", "employment_type": "Full-time", "country": "Egypt", "work_mode": "Hybrid", "company_size": "Medium"}'
```
