"""Llmops workspace module: make_screenshot.

Capture the LLMOps dashboard screenshot with Playwright.

All data in this workspace is fictitious TelcoNova data."""
# Portfolio code: llmops/make_screenshot.py
import pathlib
import sys
from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "llmops" / "screenshots"
OUT.mkdir(exist_ok=True)

with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1440, "height": 900})
    pg.goto("http://127.0.0.1:8591")
    pg.wait_for_selector("text=LLMOps dashboard")
    pg.get_by_text("Successful logged calls only.", exact=False).wait_for()
    pg.locator('[data-testid="stDataFrame"]').wait_for()
    pg.screenshot(path=str(OUT / "01_llmops_dashboard.png"), full_page=True)
    b.close()
print("saved", OUT / "01_llmops_dashboard.png")
