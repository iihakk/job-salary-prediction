"""Drives the running model service through its API, the way the demo does, and records what happened.

  python demo/scenarios.py            (the server must be running; uses the admin token admin-demo)
Writes results/scenarios.json: response times, and for three kinds of feedback the gate numbers and the decision
  1. replay   1,000 real salaries the model was never trained on
  2. shift    400 people report that "AI Agent Engineer" pays 40% more than the model says (synthetic)
  3. poison   3,000 wrong salaries (synthetic)
"""
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

API = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
TOKEN = "admin-demo"
ROOT = Path(__file__).resolve().parent.parent


def call(path, body=None, admin=False, post=False):
    headers = {"content-type": "application/json", **({"X-Admin-Token": TOKEN} if admin else {})}
    req = urllib.request.Request(API + path, data=None if body is None else json.dumps(body).encode(), headers=headers,
                                 method="POST" if (body is not None or post) else "GET")
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def wait(flag):
    time.sleep(0.5)
    while call("/health")[flag]:
        time.sleep(0.5)


def job(title, country="United States"):
    return {"job_title": title, "experience_level": "Senior", "employment_type": "Full-time", "country": country,
            "work_mode": "Remote", "company_size": "Medium"}


def feedback_round(sim):
    runs_before = len(call("/versions")["runs"])
    call("/demo/simulate", sim, admin=True)
    wait("simulating")
    t = time.time()
    call("/retrain", admin=True, post=True)
    while len(call("/versions")["runs"]) == runs_before:
        time.sleep(0.5)
    run = call("/versions")["runs"][0]
    return {"sent": sim["n"], "decision": run["decision"], "candidate": run["candidate"], "seconds": round(time.time() - t, 1), **run["detail"]}


out = {}
call("/demo/reset", admin=True, post=True)
out["first_version"] = call("/health")

#response times, each request with a title the server has not seen in this session
titles = ["Data Scientist", "Machine Learning Engineer", "LLM Engineer", "Head of Data", "Analytics Engineer", "Research Scientist"]
ms, ms_whatif = [], []
for i in range(120):
    t = time.perf_counter(); call("/predict", job(f"{titles[i % 6]} {i}")); ms.append((time.perf_counter() - t) * 1000)
for i in range(40):
    t = time.perf_counter(); call("/whatif", {**job(titles[i % 6]), "field": "country"}); ms_whatif.append((time.perf_counter() - t) * 1000)
out["predict_ms"] = {"median": round(statistics.median(ms), 1), "p95": round(sorted(ms)[int(0.95 * len(ms))], 1)}
out["whatif_ms"] = {"median": round(statistics.median(ms_whatif), 1)}
print("predict", out["predict_ms"], "whatif", out["whatif_ms"])

probe = {"shifted": job("AI Agent Engineer"), "other": job("Data Engineer"), "egypt": job("Senior ML Engineer", "Egypt")}
snap = lambda: {k: call("/predict", v)["salary_usd"] for k, v in probe.items()}

out["before"] = snap()
out["replay"] = feedback_round({"scenario": "replay", "n": 1000})
out["after_replay"] = snap()
print("replay", out["replay"]["decision"], out["replay"]["gate"])
out["shift"] = feedback_round({"scenario": "shift", "n": 400, "job_title": "AI Agent Engineer", "percent": 40})
out["after_shift"] = snap()
print("shift", out["shift"]["decision"], out["shift"]["gate"], out["before"], out["after_shift"])
out["poison"] = feedback_round({"scenario": "poison", "n": 3000})
out["after_poison"] = snap()
print("poison", out["poison"]["decision"], out["poison"]["gate"])
out["final"] = call("/health")
out["versions"] = [{k: v.get(k) for k in ("version", "status", "rows", "feedback_rows", "train_seconds", "gate")} for v in call("/versions")["versions"]]
json.dump(out, open(ROOT / "results" / "scenarios.json", "w"), indent=1)
print("saved results/scenarios.json")
