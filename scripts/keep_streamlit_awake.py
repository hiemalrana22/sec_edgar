#!/usr/bin/env python3
"""Wake a Streamlit Community Cloud app with a real browser session.

Plain HTTP (curl) returns 200 from the static sleep shell and never starts
the Python process. Playwright loads the page, clicks the wake button when
present, waits until the sleep UI is gone, then holds the session briefly
so the app counts as active.
"""

from __future__ import annotations

import argparse
import sys
import time

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

WAKE_BUTTON = "Yes, get this app back up!"
SLEEP_MARKERS = (
    "Zzzz",
    "This app has gone to sleep",
    WAKE_BUTTON,
)


def is_sleeping(page) -> bool:
    text = page.locator("body").inner_text(timeout=10_000)
    return any(marker in text for marker in SLEEP_MARKERS)


def wake_app(url: str, hold_seconds: int, wake_timeout_seconds: int) -> int:
    print(f"Opening {url}", flush=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
            viewport={"width": 1280, "height": 720},
        )
        page = context.new_page()

        try:
            page.goto(url, wait_until="domcontentloaded", timeout=120_000)
            # Give the sleep/wake UI a moment to render.
            page.wait_for_timeout(5_000)

            wake_btn = page.get_by_role("button", name=WAKE_BUTTON)
            if wake_btn.count() > 0:
                print("App is sleeping — clicking wake button", flush=True)
                wake_btn.first.click()
            else:
                print("App is awake", flush=True)

            deadline = time.monotonic() + wake_timeout_seconds
            while time.monotonic() < deadline:
                if not is_sleeping(page):
                    break
                page.wait_for_timeout(5_000)
            else:
                print(
                    "ERROR: app still shows sleep UI after wake wait",
                    file=sys.stderr,
                    flush=True,
                )
                return 1

            print(
                f"App is awake — holding session for {hold_seconds}s",
                flush=True,
            )
            page.wait_for_timeout(hold_seconds * 1000)

            if is_sleeping(page):
                print(
                    "ERROR: app fell back to sleep UI before exit",
                    file=sys.stderr,
                    flush=True,
                )
                return 1

            print("Keep-alive succeeded", flush=True)
            return 0
        except PlaywrightTimeoutError as exc:
            print(f"ERROR: timeout — {exc}", file=sys.stderr, flush=True)
            return 1
        except Exception as exc:  # noqa: BLE001 — surface any failure to Actions
            print(f"ERROR: {exc}", file=sys.stderr, flush=True)
            return 1
        finally:
            browser.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url",
        required=True,
        help="Streamlit Community Cloud app URL",
    )
    parser.add_argument(
        "--hold-seconds",
        type=int,
        default=60,
        help="Seconds to keep the browser session open after wake (default: 60)",
    )
    parser.add_argument(
        "--wake-timeout-seconds",
        type=int,
        default=120,
        help="Max seconds to wait for sleep UI to disappear (default: 120)",
    )
    args = parser.parse_args()
    return wake_app(args.url, args.hold_seconds, args.wake_timeout_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
