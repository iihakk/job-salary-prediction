"""Free-text job titles through the designed model, the way the server will handle a request.

  1. trains the designed networks on all training rows (same as final.py test)
  2. builds the input vector for a request from its six fields: one-hot codes for the five chosen fields, the year
     scaled like in training, and the text embedding of whatever title was typed
  3. prints the reply for the example request of the report (written to report/example_response.tex)
  4. prints a table of typed titles: closest known title, similarity, estimate (results/title_demo.json)
  5. measures how long the embedding and the whole request take
Needs sentence-transformers and the all-MiniLM-L6-v2 model (already used in Phase II).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402
from final import design  # noqa: E402
from class_rule import class_probs  # noqa: E402
from net import SeedEnsemble  # noqa: E402

NAMES = {"experience_level": {"Entry": "EN", "Mid": "MI", "Senior": "SE", "Executive": "EX"},
         "employment_type": {"Full-time": "FT", "Part-time": "PT", "Contract": "CT", "Freelance": "FL"},
         "work_mode": {"On-site": "0", "Hybrid": "50", "Remote": "100"},
         "company_size": {"Small": "S", "Medium": "M", "Large": "L"},
         "country": {"Egypt": "EG", "United States": "US", "Germany": "DE", "India": "IN", "Japan": "JP"}}
FIELD_TO_COLUMN = {"experience_level": "experience_level", "employment_type": "employment_type", "country": "employee_residence",
                   "work_mode": "remote_ratio", "company_size": "company_size"}
CLASS_NAMES = ["Low", "Lower-middle", "Upper-middle", "High"]


class Service:
    def __init__(self):
        import torch
        torch.set_num_threads(1)
        from sentence_transformers import SentenceTransformer
        des = design()
        assert des["variant"] == "emb"
        d = data.variant("emb")
        base = data.base()
        self.columns = [c for c in base["feature_names"] if not c.startswith("job_title__")]   # the 43 non-title columns
        self.model = SeedEnsemble(seeds=des["seeds"], **des["net"]).fit(d["Xtr"], d["ytr"])
        self.embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        #the errors every network makes on the training rows it held out: used for the range and the class chances
        self.errors = np.concatenate([d["ytr"][m.val_idx_] - m.predict(d["Xtr"][m.val_idx_]) for m in self.model.nets_])
        self.q25, self.q75 = np.quantile(self.errors, [0.25, 0.75])
        test = json.load(open(data.RESULTS / "final_test.json"))
        assert abs(self.q25 - test["range_offsets_log"]["q25"]) < 1e-6          # same networks as final.py test
        #titles the model was trained on, with their vectors and row counts, for the "closest titles" line
        counts = base["train"]["job_title_full"].value_counts()
        self.known = list(counts.index)
        self.known_rows = counts.to_numpy()
        vec = data.title_vectors()
        self.known_vec = np.vstack([vec[t] for t in self.known])
        self.year_scaled = 1.0                                      # newest training year (2025) on the 2020-2025 scale

    def embed(self, title):
        return self.embedder.encode([" ".join(title.split())], normalize_embeddings=True)[0]

    def features(self, req, title_vec):
        x = np.zeros(len(self.columns), dtype=np.float32)
        notes = []
        x[self.columns.index("work_year")] = self.year_scaled
        for field, col in FIELD_TO_COLUMN.items():
            code = NAMES[field][req[field]]
            name = f"{col}__{code}"
            if name not in self.columns:                            # no column of its own -> the "Other" column
                name = f"{col}__Other"
                notes.append(f"{req[field]} is grouped with other {'countries' if field == 'country' else 'values'}")
            x[self.columns.index(name)] = 1.0
        return np.concatenate([x, title_vec.astype(np.float32)])[None, :], notes

    def predict(self, req):
        v = self.embed(req["job_title"])
        X, notes = self.features(req, v)
        log_salary = float(self.model.predict(X)[0])
        sims = self.known_vec @ v
        top = np.argsort(-sims)[:3]
        if sims[top[0]] < 0.5:
            notes.append("the title is far from every known title")
        salary = float(np.exp(log_salary))
        chances = class_probs(np.array([log_salary]), self.errors)[0]
        return {"salary_usd": int(round(salary, -3)),
                "range_usd": [int(round(float(np.exp(log_salary + self.q25)), -3)), int(round(float(np.exp(log_salary + self.q75)), -3))],
                "salary_class": CLASS_NAMES[int(data.to_class([salary])[0])],
                "class_chances": {n: round(float(c), 2) for n, c in zip(CLASS_NAMES, chances)},
                "closest_titles": [[self.known[i], round(float(sims[i]), 2)] for i in top], "notes": notes}


def main():
    svc = Service()
    example = {"job_title": "Senior ML Engineer", "experience_level": "Senior", "employment_type": "Full-time",
               "country": "Egypt", "work_mode": "Hybrid", "company_size": "Medium"}
    reply = svc.predict(example)
    print(json.dumps(reply, indent=1))
    lines = ["\\begin{verbatim}", "200 OK", '{"prediction_id": "p-000123",', f' "salary_usd": {reply["salary_usd"]},',
             f' "range_usd": [{reply["range_usd"][0]}, {reply["range_usd"][1]}],', f' "salary_class": "{reply["salary_class"]}",',
             ' "class_chances": {' + ", ".join(f'"{n}": {c:.2f}' for n, c in list(reply["class_chances"].items())[:2]) + ",",
             "   " + ", ".join(f'"{n}": {c:.2f}' for n, c in list(reply["class_chances"].items())[2:]) + "},",
             ' "closest_titles": ['] + [f'   ["{t}", {s:.2f}]' + ("," if i < 2 else "],") for i, (t, s) in enumerate(reply["closest_titles"])] + \
            [f' "notes": {json.dumps(reply["notes"])},', ' "model_version": "2026-11-15-1"}', "\\end{verbatim}"]
    (data.ROOT / "report" / "example_response.tex").write_text("\n".join(lines) + "\n")

    #typed titles for one fixed job (Senior, Full-time, United States, On-site, Medium)
    profile = {"experience_level": "Senior", "employment_type": "Full-time", "country": "United States", "work_mode": "On-site", "company_size": "Medium"}
    typed = ["Data Scientist", "data scientist", "Sr. Data Scientist", "Machne Learning Enginer", "LLM Engineer",
             "Generative AI Researcher", "Head of Machine Learning", "Junior Data Analyst", "Chef", "asdfgh"]
    table = []
    for t in typed:
        r = svc.predict({**profile, "job_title": t})
        table.append({"typed": t, "closest": r["closest_titles"][0][0], "similarity": r["closest_titles"][0][1],
                      "known": t in svc.known, "salary_usd": r["salary_usd"], "range_usd": r["range_usd"], "notes": r["notes"]})
        print(f"{t:28s} -> {r['closest_titles'][0][0]:32s} {r['closest_titles'][0][1]:.2f}  ${r['salary_usd']:,}  {r['range_usd']}  {r['notes']}")

    #how similar is each known title to its nearest other known title (to set the "far from every title" note)
    S = svc.known_vec @ svc.known_vec.T
    np.fill_diagonal(S, -1)
    nearest = S.max(1)
    #timing of one request: embedding only, and everything
    t_embed, t_all = [], []
    for i in range(60):
        title = typed[i % len(typed)] + " " * (i // len(typed))        # new strings, so nothing is cached
        t = time.perf_counter(); svc.embed(title); t_embed.append(time.perf_counter() - t)
        t = time.perf_counter(); svc.predict({**profile, "job_title": title}); t_all.append(time.perf_counter() - t)
    import torch
    out = {"example_request": example, "example_reply": reply, "typed_titles": table,
           "known_titles": len(svc.known), "nearest_other_title_similarity": {"min": float(nearest.min()), "p05": float(np.quantile(nearest, 0.05)),
                                                                              "median": float(np.median(nearest))},
           "embed_ms": float(np.median(t_embed) * 1000), "request_ms": float(np.median(t_all) * 1000),
           "embedder_parameters": int(sum(p.numel() for p in svc.embedder.parameters())),
           "embedder_mb_float32": float(sum(p.numel() for p in svc.embedder.parameters()) * 4 / 1e6)}
    json.dump(out, open(data.RESULTS / "title_demo.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("typed_titles", "example_reply", "example_request")}, indent=1))


if __name__ == "__main__":
    main()
