"""The three tests planned in the Phase IV report. Run from the project folder:  python -m pytest tests -q

They use a copy of the first model version in a temporary registry and an empty temporary database, so the
real registry and the real feedback are not touched. Test 3 retrains twice and takes about a minute.
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TOKEN = {"X-Admin-Token": "test-token"}
JOB = {"job_title": "Senior ML Engineer", "experience_level": "Senior", "employment_type": "Full-time",
       "country": "Egypt", "work_mode": "Hybrid", "company_size": "Medium"}


@pytest.fixture(scope="session")
def service():
    tmp = Path(tempfile.mkdtemp(prefix="salary_test_"))
    real = ROOT / "registry"
    first = sorted(p.name for p in real.iterdir() if p.is_dir() and (p / "networks.pt").exists())[0]
    shutil.copytree(real / first, tmp / "registry" / first)
    json.dump({"version": first}, open(tmp / "registry" / "current.json", "w"))
    os.environ.update({"REGISTRY_DIR": str(tmp / "registry"), "DB_PATH": str(tmp / "test.db"), "ADMIN_TOKEN": "test-token",
                       "RATE_LIMIT_PER_MIN": "100000", "MIN_NEW_FEEDBACK": "100"})
    from fastapi.testclient import TestClient
    import server.app as app_module
    with TestClient(app_module.app) as client:
        yield client, app_module
    shutil.rmtree(tmp, ignore_errors=True)


# ---------------- Test 1: same encoding ----------------
def test_request_encoding_equals_training_encoding(service):
    """A row sent as a request (names typed by a person) gets exactly the numbers it gets in training."""
    client, app = service
    from salary import features as F, model as M
    b, rows = app.S.bundle, app.S.test_rows.sample(300, random_state=1)
    rows = rows.assign(work_year=b.year)                       # a request always uses the newest year
    X_train_path = F.matrix(rows, b.spec, app.S.embedder)
    X_request_path = np.vstack([M._vector(b, app.S.embedder, app.row_to_request(r))[1] for _, r in rows.iterrows()])
    assert X_train_path.shape[1] == 427
    assert np.array_equal(X_train_path, X_request_path)


def test_model_reproduces_its_test_score(service):
    """The stored networks, loaded by the server, give the test score recorded when they were trained."""
    client, app = service
    from salary.train import evaluate
    b = app.S.bundle
    score = evaluate(b, app.S.test_rows, app.S.embedder)
    assert score["rows"] == 14383
    assert abs(score["r2"] - b.meta["test_all"]["r2"]) < 1e-6
    assert score["r2"] > 0.41


# ---------------- Test 2: the API ----------------
def test_options_and_health(service):
    client, _ = service
    o = client.get("/options").json()
    assert o["experience_levels"] == ["Entry", "Mid", "Senior", "Executive"] and "Egypt" in o["countries"]
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["networks"] == 5 and h["training_rows"] >= 57530


def test_predict_valid(service):
    client, _ = service
    r = client.post("/predict", json=JOB)
    d = r.json()
    assert r.status_code == 200
    assert d["range_usd"][0] < d["salary_usd"] < d["range_usd"][1]
    assert abs(sum(d["class_chances"].values()) - 1) < 0.03 and len(d["closest_titles"]) == 3
    #the six effects of the explanation add up to the step from the average job to this estimate (on the log scale)
    total = sum(f["log_effect"] for f in d["explanation"]["fields"])
    assert abs(total - np.log(d["salary_usd"] / d["explanation"]["reference_usd"])) < 0.02


@pytest.mark.parametrize("change, field", [({"country": "Atlantis"}, "country"), ({"experience_level": "Boss"}, "experience_level"),
                                           ({"job_title": "x"}, "job_title"), ({"job_title": "12345"}, "job_title"),
                                           ({"job_title": "a" * 81}, "job_title"), ({"work_mode": None}, "work_mode")])
def test_predict_invalid(service, change, field):
    client, _ = service
    r = client.post("/predict", json={**JOB, **change})
    assert r.status_code == 422
    assert field in [p["field"] for p in r.json()["problems"]]


@pytest.mark.parametrize("title", ["data scientist", "Machne Lerning Enginer", "Chef", "asdfgh", "مهندس تعلم الآلة"])
def test_predict_odd_titles(service, title):
    """Any text is accepted: typos land near the right title, non-titles get a warning note."""
    client, _ = service
    r = client.post("/predict", json={**JOB, "job_title": title, "country": "United States"})
    assert r.status_code == 200 and 10_000 < r.json()["salary_usd"] < 1_000_000


def test_country_without_own_column_is_grouped(service):
    client, _ = service
    d = client.post("/predict", json={**JOB, "country": "Iceland"}).json()
    assert any("grouped with other countries" in n for n in d["notes"])


def test_whatif(service):
    client, _ = service
    d = client.post("/whatif", json={**JOB, "field": "experience_level"}).json()
    by = {o["value"]: o["salary_usd"] for o in d["options"]}
    assert by["Entry"] < by["Senior"] < by["Executive"]


def test_parse_job_post(service):
    client, _ = service
    text = ("We are hiring a Senior Machine Learning Engineer to join our growing start-up in Berlin. "
            "5+ years of experience with Python. This is a full-time, hybrid role.")
    job = client.post("/parse", json={"text": text}).json()["job"]
    assert job == {"experience_level": "Senior", "employment_type": "Full-time", "work_mode": "Hybrid", "company_size": "Small",
                   "country": "Germany", "job_title": "Machine Learning Engineer"}
    assert client.post("/predict", json=job).status_code == 200                 # what it returns is a valid request


def test_feedback_rules(service):
    client, _ = service
    pid = client.post("/predict", json=JOB).json()["prediction_id"]
    assert client.post("/feedback", json={"prediction_id": pid, "actual_salary_usd": 5000}).status_code == 422       # below $10k
    assert client.post("/feedback", json={"prediction_id": "p-999999", "actual_salary_usd": 70000}).status_code == 404
    assert client.post("/feedback", json={"prediction_id": pid, "actual_salary_usd": 70000}).status_code == 200
    assert client.post("/feedback", json={"prediction_id": pid, "actual_salary_usd": 70000}).status_code == 409       # used once already


def test_retrain_needs_the_admin_token(service):
    client, _ = service
    assert client.post("/retrain").status_code == 401
    assert client.post("/retrain", headers=TOKEN).json()["started"] is False            # 1 new salary, 100 needed


def test_feedback_that_arrives_during_a_retraining_waits_for_the_next(tmp_path):
    """Only the rows a retraining run saw are marked as used (or quarantined) by it."""
    from salary.store import Store
    st = Store(tmp_path / "t.db")
    for i in range(5):
        pid = st.add_prediction({}, {"job_title": "x"}, 11.5, 100000, "v1")
        st.add_feedback(pid, {"job_title": "x"}, 100000 + i, "v1")
    seen = st.feedback("accepted")[2]["id"]                    # the run started when 3 rows existed
    st.mark_used("v2", seen)
    assert st.counts()["feedback_used"] == 3 and st.counts()["feedback_waiting"] == 2
    assert st.quarantine_waiting(seen) == 0 and st.quarantine_waiting(10 ** 9) == 2


# ---------------- Test 3: retraining and the gate ----------------
def test_good_feedback_is_promoted_and_wrong_feedback_is_refused(service):
    client, app = service
    before = app.S.bundle.meta["version"]
    #600 real salaries the model never trained on, sent through the API like 600 users
    rows = app.S.replay_rows.sample(600, random_state=3)
    for _, r in rows.iterrows():
        pid = client.post("/predict", json=app.row_to_request(r)).json()["prediction_id"]
        assert client.post("/feedback", json={"prediction_id": pid, "actual_salary_usd": float(r["salary_in_usd"])}).status_code == 200
    out = app.run_retrain("test")
    assert out["decision"] == "promoted" and out["gate"]["check_passed"] and out["gate"]["feedback_passed"]
    good = app.S.bundle.meta["version"]
    assert good != before and client.get("/health").json()["model_version"] == good
    assert app.S.bundle.meta["rows"] == 57530 + out["feedback_train"]

    #3,000 wrong salaries: the candidate loses more than 0.005 on the fixed check rows, the served model stays
    app.run_simulation(app.Simulation(scenario="poison", n=3000))
    out = app.run_retrain("test")
    assert out["decision"] == "rejected" and not out["gate"]["check_passed"]
    assert client.get("/health").json()["model_version"] == good
    assert client.get("/health").json()["feedback_quarantined"] == 3000
    statuses = [v["status"] for v in client.get("/versions").json()["versions"]]
    assert statuses.count("serving") == 1 and "rejected" in statuses


def test_events_can_be_polled(service):
    """A client behind a proxy that holds streams back gets the same events from /events/poll."""
    client, _ = service
    first = client.get("/events/poll").json()
    assert first["events"][0]["type"] == "hello" and "model_version" in first["events"][0]["health"]
    pid = client.post("/predict", json=JOB).json()["prediction_id"]
    client.post("/feedback", json={"prediction_id": pid, "actual_salary_usd": 90000})
    new = client.get("/events/poll", params={"after": first["last"]}).json()
    assert new["last"] > first["last"] and "feedback_count" in [e["type"] for e in new["events"]]
    assert client.get("/events/poll", params={"after": new["last"]}).json()["events"] == []      # nothing twice
    assert client.get("/events/poll", params={"after": 10 ** 9}).json()["events"][0]["type"] == "hello"   # after a restart
