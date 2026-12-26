"""Applied AI Portfolio - Chatbot / make_screenshots.

Drive the support chatbot Streamlit chat UI with Playwright and save portfolio screenshots.

Run (Streamlit must be up on 127.0.0.1:8590):
    python -m chatbot.make_screenshots

No real subscriber or network records are used."""
# --- chatbot / make_screenshots ---------------------------------
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from playwright.sync_api import sync_playwright  # noqa: E402

URL = "http://127.0.0.1:8590"
OUT = ROOT / "chatbot" / "screenshots"
OUT.mkdir(exist_ok=True)


def send(page, text):
    count = page.get_by_role("button", name="👍").count()
    box = page.get_by_placeholder("Ask about churn, campaigns, KPIs...")
    box.click()
    box.fill(text)
    page.keyboard.press("Enter")
    page.get_by_role("button", name="👍").nth(count).wait_for(timeout=180000)


def main():
    with sync_playwright() as fpath:
        browser = fpath.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.goto(URL)
        page.get_by_placeholder("Ask about churn, campaigns, KPIs...").wait_for(timeout=90000)

        # -- screenshot 1: grounded answer with citations + feedback buttons --
        send(page, "What was the SME churn rate in March 2025?")
        page.screenshot(path=str(OUT / "01_chat_answer_citations.png"))
        print("saved 01")

        # -- screenshot 2: follow-up resolved by rewriting --
        send(page, "And in April?")
        page.get_by_text("searched as:", exact=False).last.wait_for()
        page.screenshot(path=str(OUT / "02_followup_rewriting.png"))
        print("saved 02")

        # click thumbs up on the last answer (feedback loop visible)
        ups = page.locator("button:has-text('👍')")
        ups.last.click()
        page.get_by_text("Feedback recorded. Thank you!").wait_for()
        page.screenshot(path=str(OUT / "03_feedback.png"))
        print("saved 03")

        # -- screenshot 4: out-of-scope refusal + small talk --
        page.get_by_role("button", name="Reset conversation").click()
        page.get_by_text("Feedback recorded. Thank you!").wait_for(state="hidden")
        send(page, "Write me a poem about cats.")
        send(page, "Hello!")
        page.screenshot(path=str(OUT / "04_scope_and_smalltalk.png"))
        print("saved 04")

        browser.close()


if __name__ == "__main__":
    main()
