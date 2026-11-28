"""Screenshots of the running web client for the report (report/fig_web_result.png, report/fig_web_lab.png).
  python demo/report_figures.py     (server running; playwright and Google Chrome needed)
"""
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
API = "http://127.0.0.1:8000"
HIDE_NAV = "document.querySelector('.nav').style.display = 'none'"


def box(pg, selectors, pad=10):
    b = [pg.locator(s).bounding_box() for s in selectors]
    x0, y0 = min(v["x"] for v in b) - pad, min(v["y"] for v in b) - pad
    x1, y1 = max(v["x"] + v["width"] for v in b) + pad, max(v["y"] + v["height"] for v in b) + pad
    return {"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0}


with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True)
    pg = b.new_page(viewport={"width": 900, "height": 1500}, device_scale_factor=2)
    pg.request.post(API + "/demo/reset", headers={"X-Admin-Token": "admin-demo"})
    pg.goto(API + "/")
    pg.wait_for_timeout(1200)
    pg.fill("#title", "AI Agent Engineer")
    pg.click("#go")
    pg.wait_for_timeout(2600)
    pg.evaluate(HIDE_NAV)
    pg.evaluate("window.scrollTo(0, document.querySelector('#result').offsetTop - 20)")
    pg.wait_for_timeout(700)
    pg.screenshot(path=str(ROOT / "report" / "fig_web_result.png"), clip=box(pg, [".tile-salary", ".tile-chances", ".tile-why", ".tile-titles"]))
    #the model panel after a market shift was learned
    pg.evaluate("document.querySelector('#lab').scrollIntoView()")
    pg.wait_for_timeout(1200)
    pg.fill("#token", "admin-demo")
    pg.click("[data-sim=shift]")
    pg.wait_for_timeout(3500)
    pg.click("#retrainNow")
    pg.wait_for_selector("#delta:not([hidden])", timeout=120000)
    pg.wait_for_timeout(2500)
    pg.evaluate("document.querySelector('.lab-inner').style.borderRadius = '0'")
    pg.evaluate("window.scrollTo(0, document.querySelector('.controls').getBoundingClientRect().top + window.scrollY - 30)")
    pg.wait_for_timeout(700)
    pg.screenshot(path=str(ROOT / "report" / "fig_web_lab.png"), clip=box(pg, [".controls", ".live"], pad=18))
    pg.request.post(API + "/demo/reset", headers={"X-Admin-Token": "admin-demo"})
    b.close()
print("saved report/fig_web_result.png and report/fig_web_lab.png")
