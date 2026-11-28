"""Model service: the trained model behind a REST API (FastAPI).

Endpoints of the Phase IV design
  GET  /options    the lists a client needs to build its form
  POST /predict    six fields -> salary, range, class, class chances, closest titles, explanation, prediction id
  POST /feedback   prediction id + actual salary -> stored as a new labelled row
  GET  /health     served model version, its scores, feedback counts, schedule
  POST /retrain    start a retraining now (admin token)
Added for the clients and the demo
  POST /whatif     the same job with every value of one field
  POST /parse      a pasted job post -> the six fields
  GET  /versions   every model version with its gate result, and the retraining runs
  GET  /events     live stream (server-sent events): feedback counts, training progress, gate decisions
  GET  /events/poll  the same events as plain JSON, for clients that cannot hold a stream open
  POST /demo/simulate, POST /demo/reset   feedback simulator for the demo (admin token)

Retraining runs on a schedule and on request: all original rows plus the stored feedback, trained from scratch,
and the new model is only served if it passes the gate (see run_retrain).
"""
import asyncio
import collections
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from salary import features as F
from salary import model as M
from salary.embed import Embedder
from salary.registry import Registry
from salary.store import Store
from salary.train import evaluate, load_config, train_bundle

ROOT = Path(__file__).resolve().parent.parent
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "admin-demo")
MIN_NEW_FEEDBACK = int(os.environ.get("MIN_NEW_FEEDBACK", 100))      # no retraining before this many new feedback rows
CHECK_EVERY_S = int(os.environ.get("RETRAIN_EVERY_S", 86400))         # 86400 = once a day, at midnight
HOLDOUT_SHARE = 0.2            # newest share of the feedback: not trained on, used by the gate
TOLERANCE = 0.005              # how much lower R^2 may be before a candidate is refused
Z_LIMIT = 2.0                  # feedback check: refused if worse by more than 2 standard errors of the difference
MIN_HOLDOUT = 20               # the feedback check needs at least this many rows
SALARY_MIN, SALARY_MAX = 10_000, 1_000_000
RATE_LIMIT = int(os.environ.get("RATE_LIMIT_PER_MIN", 600))
REGISTRY_DIR = Path(os.environ.get("REGISTRY_DIR", ROOT / "registry"))
DB_PATH = Path(os.environ.get("DB_PATH", ROOT / "server" / "salary.db"))


# ---------------- live events ----------------
class Bus:
    """Fan-out of events to every open /events stream. publish() may be called from any thread.
    The latest events are also kept with a running number, for clients that cannot hold a stream open (/events/poll)."""

    def __init__(self):
        self.subscribers, self.loop = set(), None
        self.recent, self.last, self.lock = collections.deque(maxlen=3000), 0, threading.Lock()

    def publish(self, kind, **data):
        event = {"type": kind, "time": time.strftime("%H:%M:%S"), **data}
        with self.lock:
            self.last += 1
            self.recent.append((self.last, event))
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self._fan_out, event)

    def since(self, after):
        with self.lock:
            return self.last, [e for n, e in self.recent if n > after]

    def _fan_out(self, event):
        for q in list(self.subscribers):
            q.put_nowait(event)


class State:
    bundle = None                  # the served model; replaced as a whole when a candidate is promoted
    retraining = False
    next_check = None
    simulating = False


S = State()
bus = Bus()
retrain_lock = threading.Lock()


# ---------------- request bodies ----------------
class Job(BaseModel):
    job_title: str = Field(min_length=2, max_length=80)
    experience_level: Literal["Entry", "Mid", "Senior", "Executive"]
    employment_type: Literal["Full-time", "Part-time", "Contract", "Freelance"]
    country: str
    work_mode: Literal["On-site", "Hybrid", "Remote"]
    company_size: Literal["Small", "Medium", "Large"]

    @field_validator("job_title")
    @classmethod
    def title_is_text(cls, v):
        v = F.clean_title(v)
        if len(v) < 2 or not any(ch.isalpha() for ch in v):
            raise ValueError("the job title must be text of 2 to 80 characters")
        return v

    @field_validator("country")
    @classmethod
    def country_is_known(cls, v):
        if v not in F.COUNTRIES:
            raise ValueError("unknown country name; GET /options lists the accepted names")
        return v


class Feedback(BaseModel):
    prediction_id: str
    actual_salary_usd: float = Field(ge=SALARY_MIN, le=SALARY_MAX)


class WhatIf(Job):
    field: Literal["experience_level", "employment_type", "country", "work_mode", "company_size"]


class JobPost(BaseModel):
    text: str = Field(min_length=10, max_length=6000)


class Simulation(BaseModel):
    scenario: Literal["replay", "shift", "poison"]
    n: int = Field(default=500, ge=10, le=5000)
    job_title: Optional[str] = "AI Agent Engineer"
    percent: float = Field(default=40, ge=-60, le=150)


# ---------------- core actions (used by the endpoints and by the simulator) ----------------
def do_predict(req, with_explanation=True):
    bundle = S.bundle
    reply, row, log_salary = M.predict(bundle, S.embedder, req, with_explanation)
    pid = S.store.add_prediction(req, row, log_salary, reply["salary_usd"], bundle.meta["version"])
    return {"prediction_id": pid, **reply}


def do_feedback(pid, salary, source="user", extra=None):
    pred = S.store.prediction(pid)
    if pred is None:
        raise HTTPException(404, {"error": "unknown prediction_id", "field": "prediction_id"})
    row = {**json.loads(pred["row"]), **(extra or {})}
    if not S.store.add_feedback(pid, row, round(salary), pred["model_version"], source):
        raise HTTPException(409, {"error": "this prediction already has feedback", "field": "prediction_id"})
    return S.store.counts()


def feedback_frame(items):
    rows = [{**{k: it["row"][k] for k in F.ROW_COLUMNS if k != "salary_in_usd"}, "salary_in_usd": it["salary_usd"]} for it in items]
    return pd.DataFrame(rows, columns=F.ROW_COLUMNS) if rows else pd.DataFrame(columns=F.ROW_COLUMNS)


def health_snapshot():
    meta = S.bundle.meta
    return {"status": "ok", "model_version": meta["version"], "trained_at": meta["created"], "training_rows": meta["rows"],
            "feedback_rows_in_model": meta.get("feedback_rows", 0), "networks": meta["networks"],
            "check_r2": meta.get("gate", {}).get("check_r2"), "test_r2_all_rows": meta.get("test_all", {}).get("r2"),
            **S.store.counts(), "min_new_feedback": MIN_NEW_FEEDBACK, "check_every_s": CHECK_EVERY_S,
            "next_check_in_s": None if S.next_check is None else max(0, int(S.next_check - time.time())),
            "retraining": S.retraining, "simulating": S.simulating}


# ---------------- retraining and the gate ----------------
def run_retrain(trigger, force=False):
    """One retraining run. Returns a short status; the details go to the store, the registry and the event stream.

    1. training rows = all original rows + the feedback, except the newest 20% of the feedback
    2. a candidate is trained from scratch (same settings, 5 networks)
    3. gate, both must hold:
         a) R^2 on the fixed check rows (Phase III test rows) is at most 0.005 below the served model
         b) on the held-out newest feedback the candidate is not clearly worse than the served model: its
            squared errors, compared row by row, are not higher by more than 2 standard errors
            (a few hundred rows are too few for a fixed R^2 margin: two equally good models differ by chance)
    4. pass: the candidate is stored, the pointer moves, the server swaps models without stopping
       fail: the served model stays; the feedback that arrived since the last promotion is quarantined
    """
    if not retrain_lock.acquire(blocking=False):
        return {"started": False, "reason": "a retraining is already running"}
    try:
        counts = S.store.counts()
        waiting = counts["feedback_waiting"]
        if waiting == 0 or (waiting < MIN_NEW_FEEDBACK and not force):
            bus.publish("retrain_skipped", trigger=trigger, feedback_waiting=waiting, needed=MIN_NEW_FEEDBACK)
            return {"started": False, "reason": f"{waiting} new feedback rows, {MIN_NEW_FEEDBACK} needed"}
        S.retraining = True
        started, t0 = time.strftime("%Y-%m-%d %H:%M:%S"), time.time()
        fb = S.store.feedback("accepted")
        last_id = fb[-1]["id"]                                  # feedback that arrives while this run trains waits for the next run
        waiting = sum(1 for f in fb if f["first_used_in"] is None)
        n_hold = max(1, int(round(HOLDOUT_SHARE * len(fb))))
        train_fb, hold_fb = fb[:-n_hold], fb[-n_hold:]
        rows = pd.concat([S.base_rows[F.ROW_COLUMNS], feedback_frame(train_fb)], ignore_index=True)
        version = S.registry.new_version()
        current = S.bundle
        bus.publish("retrain_started", trigger=trigger, candidate=version, current=current.meta["version"], rows=len(rows),
                    feedback_train=len(train_fb), feedback_holdout=len(hold_fb), feedback_new=waiting, networks=5)
        candidate = train_bundle(rows, S.embedder, S.config, version, on_progress=lambda e: bus.publish("training", **e),
                                 extra_meta={"feedback_rows": len(train_fb), "parent": current.meta["version"], "trigger": trigger})
        bus.publish("training_done", candidate=version, seconds=candidate.meta["train_seconds"], epochs=candidate.meta["epochs"])

        hold = feedback_frame(hold_fb)
        check_new, check_cur = evaluate(candidate, S.check_rows, S.embedder), evaluate(current, S.check_rows, S.embedder)
        ok_check = check_new["r2"] >= check_cur["r2"] - TOLERANCE
        z = None
        if len(hold) >= MIN_HOLDOUT:
            #paired comparison on the same rows: squared error of the candidate minus squared error of the served model
            y = np.log(hold["salary_in_usd"].to_numpy(float))
            p_new = candidate.predict_log(F.matrix(hold, candidate.spec, S.embedder))
            p_cur = current.predict_log(F.matrix(hold, current.spec, S.embedder))
            hold_new, hold_cur = F.metrics(y, p_new), F.metrics(y, p_cur)
            d = (y - p_new) ** 2 - (y - p_cur) ** 2
            z = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-12))
            ok_feedback = z <= Z_LIMIT                          # refused only if clearly worse, not by chance
        else:
            hold_new = hold_cur = None
            ok_feedback = True                                  # too few rows to compare; only check a) decides
        gate = {"check_rows": len(S.check_rows), "check_r2": round(check_new["r2"], 4), "check_r2_served": round(check_cur["r2"], 4),
                "check_passed": bool(ok_check), "feedback_rows": len(hold),
                "feedback_r2": None if hold_new is None else round(hold_new["r2"], 4),
                "feedback_r2_served": None if hold_cur is None else round(hold_cur["r2"], 4),
                "feedback_mae_usd": None if hold_new is None else round(hold_new["mae_usd"]),
                "feedback_mae_usd_served": None if hold_cur is None else round(hold_cur["mae_usd"]),
                "feedback_z": None if z is None else round(z, 2), "z_limit": Z_LIMIT,
                "feedback_passed": bool(ok_feedback), "tolerance": TOLERANCE}
        bus.publish("gate", candidate=version, **gate)
        promoted = ok_check and ok_feedback
        candidate.meta.update({"gate": gate, "check": check_new, "status": "serving" if promoted else "rejected",
                               "decided": time.strftime("%Y-%m-%d %H:%M:%S")})
        S.registry.save(candidate)
        if promoted:
            S.registry.promote(version)
            S.bundle = candidate                               # the swap: requests after this line use the new model
            S.store.mark_used(version, last_id)
            quarantined = 0
        else:
            S.registry.drop_weights(version)
            quarantined = S.store.quarantine_waiting(last_id)
        decision = "promoted" if promoted else "rejected"
        detail = {"gate": gate, "rows": len(rows), "feedback_train": len(train_fb), "feedback_holdout": len(hold_fb),
                  "quarantined": quarantined, "seconds": round(time.time() - t0, 1), "served_before": current.meta["version"]}
        S.store.add_run(started, trigger, decision, version, detail)
        bus.publish("decision", decision=decision, candidate=version, serving=S.bundle.meta["version"], quarantined=quarantined,
                    seconds=detail["seconds"], health=health_snapshot())
        return {"started": True, "decision": decision, "candidate": version, **detail}
    except Exception as e:                                      # the served model is untouched by a failed run
        bus.publish("retrain_failed", error=str(e))
        raise
    finally:
        S.retraining = False
        retrain_lock.release()


async def scheduler():
    """Checks on a fixed interval (once a day at midnight by default) whether enough new feedback has arrived."""
    while True:
        if CHECK_EVERY_S >= 86400:
            now = time.localtime()
            wait = 86400 - (now.tm_hour * 3600 + now.tm_min * 60 + now.tm_sec)
        else:
            wait = CHECK_EVERY_S
        S.next_check = time.time() + wait
        await asyncio.sleep(wait)
        if S.store.counts()["feedback_waiting"] >= MIN_NEW_FEEDBACK and not S.retraining and not S.simulating:
            await asyncio.get_running_loop().run_in_executor(None, run_retrain, "schedule")
        else:
            bus.publish("schedule_check", feedback_waiting=S.store.counts()["feedback_waiting"], needed=MIN_NEW_FEEDBACK)


# ---------------- feedback simulator (demo) ----------------
CODE_TO_NAME = {f: {code: name for name, code in names.items()} for f, names in F.NAMES.items()}


def row_to_request(r, title=None):
    return {"job_title": title or r["job_title"], "experience_level": CODE_TO_NAME["experience_level"][r["experience_level"]],
            "employment_type": CODE_TO_NAME["employment_type"].get(r["employment_type"], "Freelance"),
            "country": F.COUNTRY_NAME.get(r["employee_residence"], "United States"),
            "work_mode": CODE_TO_NAME["work_mode"][str(r["remote_ratio"])], "company_size": CODE_TO_NAME["company_size"][r["company_size"]]}


def run_simulation(sim):
    """Sends feedback the way many users would: POST /predict then POST /feedback for every simulated person.

    replay   real salaries: rows of the original data that no model was trained on and that the gate never uses
    shift    synthetic: the market for one title pays `percent` more than the model thinks (people report it)
    poison   synthetic: wrong salaries (random between $10k and $1M) for ordinary jobs
    """
    S.simulating = True
    try:
        rng = np.random.default_rng(int(time.time()))
        if sim.scenario == "replay":
            used = S.store.replayed_row_ids()
            pool = S.replay_rows[~S.replay_rows["row_id"].isin(used)]
            rows = pool.sample(n=min(sim.n, len(pool)), random_state=int(rng.integers(1 << 30)))
        else:
            rows = S.base_rows.sample(n=sim.n, random_state=int(rng.integers(1 << 30)))
        sent = 0
        bus.publish("simulation_started", scenario=sim.scenario, n=len(rows))
        for _, r in rows.iterrows():
            req = row_to_request(r, F.clean_title(sim.job_title) if sim.scenario == "shift" else None)
            p = do_predict(req, with_explanation=False)
            if sim.scenario == "replay":
                salary, extra = float(r["salary_in_usd"]), {"source_row_id": int(r["row_id"])}
            elif sim.scenario == "shift":
                salary, extra = p["salary_usd"] * (1 + sim.percent / 100) * float(np.exp(rng.normal(0, 0.2))), None
            else:
                salary, extra = float(rng.uniform(SALARY_MIN, SALARY_MAX)), None
            do_feedback(p["prediction_id"], float(np.clip(salary, SALARY_MIN, SALARY_MAX)), source=sim.scenario, extra=extra)
            sent += 1
            if sent % 50 == 0:
                bus.publish("feedback_count", sent=sent, of=len(rows), **S.store.counts())
        bus.publish("simulation_done", scenario=sim.scenario, sent=sent, **S.store.counts())
    finally:
        S.simulating = False


# ---------------- application ----------------
def bootstrap():
    """First start: train version 1 from the original rows and score it on all test rows."""
    print("no model in the registry: training the first version ...", flush=True)
    version = S.registry.new_version()
    b = train_bundle(S.base_rows[F.ROW_COLUMNS], S.embedder, S.config, version, extra_meta={"feedback_rows": 0, "trigger": "first version"})
    check = evaluate(b, S.check_rows, S.embedder)
    b.meta.update({"test_all": evaluate(b, S.test_rows, S.embedder), "check": check, "status": "serving",
                   "gate": {"check_rows": len(S.check_rows), "check_r2": round(check["r2"], 4)}})
    S.registry.save(b)
    S.registry.promote(version)
    print(f"version {version}: R2 on all {len(S.test_rows)} test rows = {b.meta['test_all']['r2']:.4f}", flush=True)
    return b


def start_state():
    S.config = load_config()
    S.embedder = Embedder()
    S.base_rows = F.load_rows("train")
    S.test_rows = F.load_rows("test")
    S.check_rows = S.test_rows[S.test_rows["role"] == "gate"].reset_index(drop=True)
    S.replay_rows = S.test_rows[S.test_rows["role"] == "replay"].reset_index(drop=True)
    S.registry = Registry(REGISTRY_DIR)
    S.store = Store(DB_PATH)
    current = S.registry.current_version()
    S.bundle = S.registry.load(current) if current else bootstrap()
    threading.Thread(target=S.embedder.model, daemon=True).start()        # load the sentence model before the first request


@asynccontextmanager
async def lifespan(app):
    start_state()
    bus.loop = asyncio.get_running_loop()
    task = asyncio.create_task(scheduler())
    yield
    task.cancel()


app = FastAPI(title="AI salary model service", version="1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
_hits = collections.defaultdict(collections.deque)


@app.middleware("http")
async def rate_limit(request: Request, call_next):
    """At most RATE_LIMIT requests per minute from one address."""
    if request.url.path in ("/events", "/events/poll"):      # the live panel is not counted
        return await call_next(request)
    ip, now = (request.client.host if request.client else "?"), time.time()
    q = _hits[ip]
    while q and q[0] < now - 60:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        return JSONResponse({"error": "too many requests, try again in a minute"}, status_code=429)
    q.append(now)
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def invalid_request(request, exc):
    """422 with the name of every wrong field and what is accepted."""
    problems = []
    for e in exc.errors():
        field = str(e["loc"][-1]) if e["loc"] else "body"
        allowed = list(e.get("ctx", {}).get("expected", "").replace("'", "").split(", ")) if e["type"] == "literal_error" else None
        if allowed:
            allowed = [a.replace(" or ", ", ").split(", ") for a in allowed]
            allowed = [x for part in allowed for x in part]
        problems.append({"field": field, "message": e["msg"].replace("Value error, ", ""), **({"allowed": allowed} if allowed else {})})
    return JSONResponse({"error": "invalid request", "problems": problems}, status_code=422)


@app.exception_handler(HTTPException)
async def http_error(request, exc):
    body = exc.detail if isinstance(exc.detail, dict) else {"error": exc.detail}
    return JSONResponse(body, status_code=exc.status_code)


def admin(token):
    if token != ADMIN_TOKEN:
        raise HTTPException(401, {"error": "this endpoint needs the admin token (header X-Admin-Token)"})


@app.get("/options")
def options():
    b = S.bundle
    own = [F.COUNTRY_NAME[c] for c in b.spec["categories"]["employee_residence"] if c in F.COUNTRY_NAME]
    top = np.argsort(-b.title_counts)[:60]
    return {"experience_levels": list(F.NAMES["experience_level"]), "employment_types": list(F.NAMES["employment_type"]),
            "work_modes": list(F.NAMES["work_mode"]), "company_sizes": list(F.NAMES["company_size"]),
            "countries": sorted(F.COUNTRIES), "countries_with_own_column": own,
            "title_examples": [b.titles[i] for i in top], "title_length": [2, 80],
            "salary_classes": [{"name": n, "from_usd": lo, "to_usd": hi} for n, lo, hi in
                               zip(F.CLASS_NAMES, [0, 100_000, 150_000, 200_000], [100_000, 150_000, 200_000, None])],
            "feedback_salary_usd": [SALARY_MIN, SALARY_MAX]}


@app.post("/predict")
def predict(job: Job):
    return do_predict(job.model_dump())


@app.post("/feedback")
def feedback(fb: Feedback):
    counts = do_feedback(fb.prediction_id, fb.actual_salary_usd)
    bus.publish("feedback_count", **counts)
    return {"status": "stored", "feedback_waiting": counts["feedback_waiting"], "needed_for_retraining": MIN_NEW_FEEDBACK}


@app.post("/whatif")
def whatif(q: WhatIf):
    req = q.model_dump()
    field = req.pop("field")
    return {"field": field, "options": M.what_if(S.bundle, S.embedder, req, field), "model_version": S.bundle.meta["version"]}


@app.post("/parse")
def parse(post: JobPost):
    """A pasted job post -> the six fields (rules for five of them, the title by embedding similarity)."""
    from salary.parse import parse_job_post
    return parse_job_post(post.text, S.bundle, S.embedder)


@app.get("/health")
def health():
    return health_snapshot()


@app.get("/versions")
def versions():
    return {"serving": S.bundle.meta["version"], "versions": S.registry.versions(), "runs": S.store.runs()}


@app.post("/retrain", status_code=202)
async def retrain(force: bool = False, x_admin_token: Optional[str] = Header(default=None)):
    admin(x_admin_token)
    if S.retraining:
        raise HTTPException(409, {"error": "a retraining is already running"})
    waiting = S.store.counts()["feedback_waiting"]
    if waiting == 0 or (waiting < MIN_NEW_FEEDBACK and not force):
        return JSONResponse({"started": False, "reason": f"{waiting} new feedback rows, {MIN_NEW_FEEDBACK} needed"}, status_code=200)
    asyncio.get_running_loop().run_in_executor(None, run_retrain, "request", force)
    return {"started": True, "feedback_waiting": waiting}


@app.post("/demo/simulate", status_code=202)
async def simulate(sim: Simulation, x_admin_token: Optional[str] = Header(default=None)):
    admin(x_admin_token)
    if S.simulating:
        raise HTTPException(409, {"error": "a simulation is already running"})
    asyncio.get_running_loop().run_in_executor(None, run_simulation, sim)
    return {"started": True, "scenario": sim.scenario, "n": sim.n}


@app.post("/demo/reset")
def reset(x_admin_token: Optional[str] = Header(default=None)):
    """Back to the first version with an empty feedback table (to repeat the demo)."""
    admin(x_admin_token)
    if S.retraining or S.simulating:
        raise HTTPException(409, {"error": "busy"})
    vs = S.registry.versions()
    first = vs[0]["version"]
    import shutil
    S.registry.promote(first)
    S.bundle = S.registry.load(first)
    for v in vs[1:]:
        shutil.rmtree(S.registry.root / v["version"], ignore_errors=True)
    with S.store.lock:
        for t in ["predictions", "feedback", "retrain_runs"]:
            S.store.db.execute(f"delete from {t}")
        S.store.db.commit()
    bus.publish("reset", health=health_snapshot())
    return health_snapshot()


@app.get("/events")
async def events():
    q = asyncio.Queue()
    bus.subscribers.add(q)

    async def stream():
        try:
            yield f"data: {json.dumps({'type': 'hello', 'health': health_snapshot()})}\n\n"
            while True:
                try:
                    yield f"data: {json.dumps(await asyncio.wait_for(q.get(), timeout=15))}\n\n"
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            bus.subscribers.discard(q)
    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/events/poll")
def events_poll(after: int = -1):
    """The events of /events as plain JSON, for a client behind a proxy that holds streams back.
    Send the `last` number of the previous reply as `after`; the first call gets the current state."""
    last, new = bus.since(after)
    if after < 0 or after > last:        # first call, or the server was restarted since
        return {"last": last, "events": [{"type": "hello", "health": health_snapshot()}]}
    return {"last": last, "events": new}


WEB = ROOT / "clients" / "web"
if WEB.exists():
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
