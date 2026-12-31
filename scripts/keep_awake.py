"""Open the live app in a real browser, so Streamlit counts a visitor and stays awake.

A plain web request is not enough. It does not run the app's page. Nothing is
typed or clicked in the app itself, so no AI requests are used.
"""
import os
import sys
import time

from playwright.sync_api import Error, sync_playwright

URL = os.getenv("APP_URL", "https://style-is-not-truth.streamlit.app/")
WAIT_SECONDS = 180  # waking a sleeping app can take a couple of minutes


def app_loaded(page) -> bool:
    for frame in page.frames:  # the app sits inside a frame
        try:
            if frame.get_by_role("button", name="Check this story").count():
                return True
        except Error:  # the frame was replaced while loading
            pass
    return False


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=os.getenv("BROWSER_CHANNEL") or None)
        page = browser.new_page()
        page.goto(URL, timeout=90_000)
        end = time.time() + WAIT_SECONDS
        while time.time() < end:
            wake = page.get_by_role("button", name="get this app back up")
            if wake.count():
                print("The app was asleep. Waking it.")
                wake.first.click()
            if app_loaded(page):
                time.sleep(15)  # stay a moment, like a real visitor
                print("The app is awake.")
                return
            time.sleep(3)
        sys.exit("The app did not load.")


if __name__ == "__main__":
    main()
