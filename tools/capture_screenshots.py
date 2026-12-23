"""Capture screenshots of the running dashboard (one per tab).

Usage: start the app (streamlit run app.py), then
       python tools/capture_screenshots.py [base_url] [out_dir]
Requires: pip install playwright && playwright install chromium
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "screenshots")
OUT.mkdir(exist_ok=True)

SHOTS = [
    ("01_network_status", "", "Network Overview"),
    ("02_fault_detection", "", "Fault Detection"),
    ("03_affected_loads_priority", "", "Load Prioritization"),
    ("04_resource_allocation", "", "Resource Allocation"),
    ("05_restoration_sequence", "", "Restoration Sequence"),
    ("06_replanning_resource_failure", "?event=resource_failure&resource=TS1&after=3", "Dynamic Re-planning"),
    ("07_replanning_new_fault", "?event=new_fault&segment=S1-3&after=2", "Dynamic Re-planning"),
    ("08_batch_evaluation", "", "Batch Evaluation"),
]


def wait_idle(page):
    page.wait_for_selector('.gr-kpi', timeout=180_000)
    page.wait_for_timeout(1500)
    page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')"
                           " || !document.querySelector('[data-testid=\"stStatusWidget\"]').innerText.includes('Running')",
                           timeout=180_000)
    page.wait_for_timeout(2500)


def collapse_sidebar(page):
    side = page.locator('[data-testid="stSidebar"]')
    if side.count() and side.get_attribute("aria-expanded") != "false":
        side.hover()
        btn = page.locator('[data-testid="stSidebarCollapseButton"] button, [data-testid="stSidebarCollapseButton"]').first
        btn.click(force=True)
        page.wait_for_timeout(1200)


with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1366, "height": 900}, device_scale_factor=2)
    for name, query, tab in SHOTS:
        page.goto(BASE + "/" + query)
        wait_idle(page)
        page.get_by_role("tab", name=tab).click()
        page.wait_for_timeout(2500)
        if page.locator('[data-testid="stException"]').count():
            raise SystemExit(f"Exception shown in app on {name}")
        if name == "05_restoration_sequence":
            page.get_by_role("button", name="Approve recommended plan").click()
            wait_idle(page)
            page.get_by_role("tab", name=tab).click()
            page.wait_for_timeout(2000)
        if name == "01_network_status":
            page.screenshot(path=str(OUT / f"{name}.png"))          # whole dashboard incl. inputs
        else:
            collapse_sidebar(page)
            page.locator('[role="tabpanel"]:visible').first.screenshot(path=str(OUT / f"{name}.png"))
        print("saved", name)
    browser.close()
