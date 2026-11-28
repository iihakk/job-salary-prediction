"""SQLite store of the server: every prediction made, every feedback received, every retraining run.

Feedback is stored as typed (names, not encoded numbers), so a later model with another encoding can still use it.
status of a feedback row: accepted (waiting or already used for training) or quarantined (it arrived before a
retraining that failed the gate; kept for review, not used again).
"""
import json
import sqlite3
import threading
import time

SCHEMA = """
create table if not exists predictions (id text primary key, created text, request text, row text, log_salary real,
                                        salary_usd integer, model_version text);
create table if not exists feedback (id integer primary key autoincrement, prediction_id text unique, created text,
                                     row text, salary_usd integer, model_version text, source text, status text,
                                     first_used_in text);
create table if not exists retrain_runs (id integer primary key autoincrement, started text, finished text, trigger text,
                                         decision text, candidate text, detail text);
"""


class Store:
    def __init__(self, path):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock:
            self.db.executescript(SCHEMA)
            self.db.execute("pragma journal_mode=wal")
            self.db.execute("pragma synchronous=normal")
            self.db.commit()

    def _now(self):
        return time.strftime("%Y-%m-%d %H:%M:%S")

    # ---------------- predictions ----------------
    def add_prediction(self, request, row, log_salary, salary_usd, version):
        with self.lock:
            n = self.db.execute("select count(*) from predictions").fetchone()[0] + 1
            pid = f"p-{n:06d}"
            self.db.execute("insert into predictions values (?,?,?,?,?,?,?)",
                            (pid, self._now(), json.dumps(request), json.dumps(row), log_salary, salary_usd, version))
            self.db.commit()
        return pid

    def prediction(self, pid):
        with self.lock:
            r = self.db.execute("select * from predictions where id = ?", (pid,)).fetchone()
        return dict(r) if r else None

    # ---------------- feedback ----------------
    def add_feedback(self, pid, row, salary_usd, version, source="user"):
        """Returns False if this prediction already has feedback."""
        with self.lock:
            try:
                self.db.execute("insert into feedback (prediction_id, created, row, salary_usd, model_version, source, status) "
                                "values (?,?,?,?,?,?,'accepted')", (pid, self._now(), json.dumps(row), int(salary_usd), version, source))
                self.db.commit()
                return True
            except sqlite3.IntegrityError:
                return False

    def feedback(self, status="accepted"):
        """Feedback rows as dicts in the order they arrived."""
        with self.lock:
            rs = self.db.execute("select * from feedback where status = ? order by id", (status,)).fetchall()
        out = []
        for r in rs:
            d = dict(r)
            d["row"] = json.loads(d["row"])
            out.append(d)
        return out

    def counts(self):
        with self.lock:
            c = self.db.execute("select count(*) total, sum(status='accepted' and first_used_in is null) waiting, "
                                "sum(status='accepted' and first_used_in is not null) used, sum(status='quarantined') quarantined "
                                "from feedback").fetchone()
            p = self.db.execute("select count(*) from predictions").fetchone()[0]
        return {"predictions": p, "feedback_total": c["total"] or 0, "feedback_waiting": c["waiting"] or 0,
                "feedback_used": c["used"] or 0, "feedback_quarantined": c["quarantined"] or 0}

    def mark_used(self, version, up_to_id):
        """Feedback up to this id took part in the run that produced `version`; later rows wait for the next run."""
        with self.lock:
            self.db.execute("update feedback set first_used_in = ? where status = 'accepted' and first_used_in is null and id <= ?", (version, up_to_id))
            self.db.commit()

    def quarantine_waiting(self, up_to_id):
        with self.lock:
            n = self.db.execute("update feedback set status = 'quarantined' where status = 'accepted' and first_used_in is null and id <= ?", (up_to_id,)).rowcount
            self.db.commit()
        return n

    def replayed_row_ids(self):
        with self.lock:
            rs = self.db.execute("select row from feedback where source = 'replay'").fetchall()
        return {json.loads(r["row"]).get("source_row_id") for r in rs}

    # ---------------- retraining runs ----------------
    def add_run(self, started, trigger, decision, candidate, detail):
        with self.lock:
            self.db.execute("insert into retrain_runs (started, finished, trigger, decision, candidate, detail) values (?,?,?,?,?,?)",
                            (started, self._now(), trigger, decision, candidate, json.dumps(detail)))
            self.db.commit()

    def runs(self, limit=30):
        with self.lock:
            rs = self.db.execute("select * from retrain_runs order by id desc limit ?", (limit,)).fetchall()
        return [{**dict(r), "detail": json.loads(r["detail"])} for r in rs]
