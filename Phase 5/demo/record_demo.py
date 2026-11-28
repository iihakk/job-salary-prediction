"""Records the video demo: drives the real web client in Chrome through the whole flow, with captions on screen.

  RETRAIN_EVERY_S=20 python run_server.py     in one terminal (the scheduled check every 20 seconds)
  python demo/record_demo.py                  in another (needs the playwright package with its Chromium)
Writes demo/demo_web.webm. Nothing is mocked: every number on screen comes from the running model service.
The console part is a real session of clients/console/salary_cli.py, replayed as text at the end.
"""
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
API = "http://127.0.0.1:8000"
W, H = 1280, 800

CAPTION_JS = """
(text) => {
  let c = document.getElementById('demoCaption');
  if (!c) {
    c = document.createElement('div'); c.id = 'demoCaption'; document.body.appendChild(c);
    c.style.cssText = 'position:fixed;left:50%;bottom:26px;transform:translateX(-50%);z-index:99;max-width:920px;padding:14px 24px;border-radius:18px;' +
      'background:rgba(11,27,58,.94);color:#fff;font:600 19px/1.35 "Nunito Sans","Avenir Next",system-ui,sans-serif;text-align:center;' +
      'box-shadow:0 14px 40px rgba(11,27,58,.35);transition:opacity .35s;border:1px solid rgba(255,255,255,.18)';
  }
  c.style.opacity = 0; setTimeout(() => { c.textContent = text; c.style.opacity = 1; }, 180);
}
"""


def run():
    console_text = subprocess.run([sys.executable, str(ROOT / "clients" / "console" / "salary_cli.py")], capture_output=True, text=True,
                                  input="Computer Vision Engineer\n3\n1\nGermany\n3\n3\n120000\nn\n").stdout
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        ctx = browser.new_context(viewport={"width": W, "height": H}, record_video_dir=str(ROOT / "demo" / "_video"), record_video_size={"width": W, "height": H})
        pg = ctx.new_page()
        health = lambda: pg.request.get(API + "/health").json()
        runs = lambda: len(pg.request.get(API + "/versions").json()["runs"])

        def simulate(selector):
            pg.click(selector)
            pg.wait_for_timeout(800)
            while health()["simulating"]:
                pg.wait_for_timeout(300)
            pg.wait_for_timeout(1500)

        def retrain(by_schedule=False):
            n = runs()
            if not by_schedule and not health()["retraining"]:      # the scheduled check may already have started it
                pg.click("#retrainNow")
            while runs() == n:
                pg.wait_for_timeout(300)
            pg.wait_for_selector("#decision:not([hidden])", timeout=30000)
            pg.wait_for_timeout(1800)

        say = lambda text, hold=3.2: (pg.evaluate(CAPTION_JS, text), pg.wait_for_timeout(int(hold * 1000)))
        view = lambda sel, block="center": (pg.evaluate("([s, b]) => document.querySelector(s).scrollIntoView({behavior: 'smooth', block: b})", [sel, block]), pg.wait_for_timeout(900))

        pg.request.post(API + "/demo/reset", headers={"X-Admin-Token": "admin-demo"})
        pg.goto(API + "/")
        pg.wait_for_timeout(1200)
        say("Paylens, the web client. It holds no model: every number comes from the model service through its REST API.", 4.5)

        # 1. a prediction from a typed title
        say("The job title is free text. The other five answers are picked.", 2.2)
        pg.fill("#title", "")
        pg.type("#title", "LLM Engineer", delay=85)
        pg.wait_for_timeout(500)
        pg.click("#go")
        pg.wait_for_timeout(2600)
        say("POST /predict returns the salary, the range half of similar jobs fall in, and the salary class.", 4.5)
        view(".tile-why")
        say("Why this number: how much each answer moved the estimate away from an average job, and the closest titles the model knows.", 5)

        # 2. the form drives new requests
        view("#estimate", "start")
        say("Changing an answer sends a new request.", 1.6)
        pg.click("#seg-experience_level button:has-text('Executive')")
        pg.wait_for_timeout(1700)
        view(".tile-salary")
        pg.wait_for_timeout(1300)
        view("#estimate", "start")
        pg.fill("#title", "")
        pg.type("#title", "Machne Lerning Enginer", delay=70)
        pg.keyboard.press("Enter")
        pg.wait_for_timeout(1600)
        view(".tile-titles")
        say("A title with typing errors still lands next to the right titles, because the title is read as text.", 4.5)

        # 3. what-if
        view(".tile-whatif")
        say("What if: the same job in every country (POST /whatif).", 3)
        pg.click("#whatifTabs button:has-text('Experience')")
        pg.wait_for_timeout(1500)
        pg.click(".wi-row:has-text('Senior')")
        pg.wait_for_timeout(1500)
        say("Clicking a bar switches the form to that answer.", 2.5)

        # 3b. a pasted job post
        view("#estimate", "start")
        say("The form can also fill itself from a pasted job advert (POST /parse).", 2)
        pg.click("#pasteToggle")
        pg.fill("#postText", "We are hiring a Senior Machine Learning Engineer to join our growing start-up in Berlin. 5+ years of experience with Python and PyTorch. This is a full-time, hybrid role.")
        pg.wait_for_timeout(1200)
        pg.click("#parseGo")
        pg.wait_for_timeout(2600)
        view(".tile-salary")
        pg.wait_for_timeout(2200)

        # 4. feedback
        view(".tile-feedback")
        say("If the user knows the actual salary, POST /feedback stores it as a new labelled example.", 2.5)
        pg.type("#actual", "185000", delay=90)
        pg.click("#sendFb")
        pg.wait_for_timeout(2300)

        # 5. the model lab: real salaries
        view("#estimate", "start")
        pg.fill("#title", "")
        pg.type("#title", "AI Agent Engineer", delay=60)
        pg.keyboard.press("Enter")
        pg.wait_for_timeout(1800)
        view(".lab-head", "start")
        say("The model keeps learning. This panel follows the server live through GET /events.", 3.5)
        view(".lab-grid", "start")
        pg.fill("#token", "admin-demo")
        say("A simulator stands in for many users. First: 1,000 real salaries that no model was trained on.", 3)
        simulate("[data-sim=replay]")
        say("The server checks for new feedback on a schedule: every 20 seconds in this demo, once a day by default. Nobody clicks anything now.", 2)
        retrain(by_schedule=True)
        say("The scheduled check started a retraining by itself: five networks, from scratch. The gate: no loss on the fixed check rows, and not clearly worse on held-out feedback. It passed and is now served.", 7.5)

        # 6. market shift
        say("Second: 400 people report that an AI Agent Engineer earns 40% more than the model says. This time an admin starts the retraining (POST /retrain).", 3.5)
        simulate("[data-sim=shift]")
        retrain()
        say("The new model learned it. The estimate for the job in the form moved, and the server swapped models without a restart.", 6)

        # 7. wrong salaries
        say("Third: 3,000 wrong salaries.", 2)
        simulate("[data-sim=poison]")
        retrain()
        say("The candidate lost too much on the fixed check rows. It is refused, the served model stays, and the wrong rows are quarantined.", 6)
        view(".timeline", "end")
        say("Every version stays in the registry with its gate result.", 3.5)

        # 8. the console client (a real session, replayed as text)
        pg.set_content("<body style='margin:0;background:#0b1b3a;color:#dbe6ff;font:15px/1.5 Menlo,monospace'><pre id='t' style='padding:26px 34px;margin:0;white-space:pre-wrap'></pre></body>")
        say("The console client asks the same questions in a terminal and uses the same API.", 2)
        lines = ["$ python clients/console/salary_cli.py"] + console_text.splitlines()
        for i in range(0, len(lines), 3):
            pg.evaluate("(t) => { const e = document.getElementById('t'); e.textContent += t; window.scrollTo(0, document.body.scrollHeight); }", "\n".join(lines[i:i + 3]) + "\n")
            pg.wait_for_timeout(260)
        pg.wait_for_timeout(4500)
        say("Model service, web client, console client, feedback and gated retraining. End of the demo.", 4)
        video = pg.video
        ctx.close()
        out = ROOT / "demo" / "demo_web.webm"
        Path(video.path()).replace(out)
        browser.close()
    print("saved", out, f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    t = time.time()
    run()
    print(f"{time.time() - t:.0f} s")
