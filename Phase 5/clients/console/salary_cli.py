"""Console client of the salary model service (standard library only, no model and no encoding inside).

  python clients/console/salary_cli.py                       asks the six questions, shows the estimate, asks for feedback
  python clients/console/salary_cli.py --api http://host:8000
  python clients/console/salary_cli.py health | versions
  python clients/console/salary_cli.py retrain --token admin-demo
"""
import argparse
import json
import sys
import urllib.error
import urllib.request


def call(api, path, body=None, token=None, method=None):
    headers = {"content-type": "application/json"}
    if token:
        headers["X-Admin-Token"] = token
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(api + path, data=data, headers=headers, method=method or ("POST" if body is not None else "GET"))
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")
    except urllib.error.URLError as e:
        sys.exit(f"Cannot reach the model service at {api} ({e.reason}). Start it with: python run_server.py")


def money(n):
    return f"${n:,.0f}"


def choose(question, values, default=None):
    print(f"\n{question}")
    for i, v in enumerate(values, 1):
        print(f"  {i}. {v}")
    while True:
        a = input(f"Number{f' [{default}]' if default else ''}: ").strip()
        if not a and default:
            return default
        if a.isdigit() and 1 <= int(a) <= len(values):
            return values[int(a) - 1]
        print("Please type one of the numbers.")


def ask_country(countries):
    while True:
        a = input("\nCountry of residence (type the name or its first letters) [United States]: ").strip() or "United States"
        exact = [c for c in countries if c.lower() == a.lower()]
        hits = exact or [c for c in countries if c.lower().startswith(a.lower())] or [c for c in countries if a.lower() in c.lower()]
        if len(hits) == 1:
            return hits[0]
        if hits:
            print("Which one? " + ", ".join(hits[:12]))
        else:
            print("No country with that name. Try again.")


def show(reply):
    print("\n" + "=" * 62)
    print(f"  Estimated yearly salary   {money(reply['salary_usd'])}   ({reply['salary_class']} class)")
    print(f"  Half of similar jobs pay  {money(reply['range_usd'][0])} to {money(reply['range_usd'][1])}")
    print("=" * 62)
    print("Chance of each salary class")
    for name, p in reply["class_chances"].items():
        print(f"  {name:<13} {'#' * round(p * 30):<30} {p:4.0%}")
    ex = reply.get("explanation")
    if ex:
        print(f"Why this number (an average job in the data: {money(ex['reference_usd'])})")
        for f in sorted(ex["fields"], key=lambda f: -abs(f["log_effect"])):
            print(f"  {f['field'].replace('_', ' '):<17} {str(f['value'])[:26]:<26} {f['percent']:+6.1f}%")
    print("Closest titles the model knows")
    for title, sim in reply["closest_titles"]:
        print(f"  {title:<40} {sim:4.0%} similar")
    for note in reply["notes"]:
        print(f"  note: {note}")
    print(f"(prediction {reply['prediction_id']}, model version {reply['model_version']})")


def session(api):
    status, o = call(api, "/options")
    print("AI and data job salary estimate. Answers go to the model service at " + api)
    while True:
        while True:
            title = input("\nJob title (any text): ").strip()
            if title:
                break
        job = {"job_title": title,
               "experience_level": choose("Experience level", o["experience_levels"], "Senior"),
               "employment_type": choose("Employment type", o["employment_types"], "Full-time"),
               "country": ask_country(o["countries"]),
               "work_mode": choose("Work mode", o["work_modes"], "On-site"),
               "company_size": choose("Company size", o["company_sizes"], "Medium")}
        status, reply = call(api, "/predict", job)
        if status != 200:
            for p in reply.get("problems", [{"field": "request", "message": reply.get("error", "refused")}]):
                print(f"  The server did not accept {p['field']}: {p['message']}")
            continue
        show(reply)
        a = input("\nDo you know the actual yearly salary for this job? Type it in dollars, or press Enter to skip: ").strip().replace(",", "").replace("$", "")
        if a:
            try:
                status, fb = call(api, "/feedback", {"prediction_id": reply["prediction_id"], "actual_salary_usd": float(a)})
            except ValueError:
                status, fb = 0, {"error": "that was not a number"}
            if status == 200:
                print(f"Stored. {fb['feedback_waiting']} new salaries so far; the server retrains once it has {fb['needed_for_retraining']}.")
            else:
                print("Not stored: " + (fb.get("error") or fb.get("problems", [{}])[0].get("message", "refused")))
        if input("\nAnother job? [y/N]: ").strip().lower() not in ("y", "yes"):
            return


def main():
    ap = argparse.ArgumentParser(description="Console client of the salary model service")
    ap.add_argument("command", nargs="?", default="ask", choices=["ask", "health", "versions", "retrain"])
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--token", default=None, help="admin token (retrain only)")
    ap.add_argument("--force", action="store_true", help="retrain even with fewer new salaries than the server asks for")
    a = ap.parse_args()
    api = a.api.rstrip("/")
    if a.command == "ask":
        try:
            session(api)
        except (KeyboardInterrupt, EOFError):
            print()
    elif a.command == "health":
        print(json.dumps(call(api, "/health")[1], indent=1))
    elif a.command == "versions":
        _, d = call(api, "/versions")
        for v in d["versions"]:
            g = v.get("gate") or {}
            print(f"{v['version']:<14} {v.get('status', ''):<9} rows {v['rows']:>6,}  from feedback {v.get('feedback_rows', 0):>5,}  check R2 {g.get('check_r2')}")
    else:
        status, d = call(api, "/retrain" + ("?force=true" if a.force else ""), token=a.token, method="POST")
        print(status, json.dumps(d))


if __name__ == "__main__":
    main()
