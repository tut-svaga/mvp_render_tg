#!/usr/bin/env python3
"""Keep a browser-rendered Forex Factory calendar HTML file refreshed.

This uses a normal visible Firefox/Playwright browser session. It does not
bypass security verification, CAPTCHA, or other access controls. If the site
asks for a human check, the script leaves the page open and waits for the
calendar rows to appear.
"""
from __future__ import annotations

import argparse
import logging
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

try:
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
    from playwright.sync_api import sync_playwright
except ImportError as exc:  # Keep this optional for the regular scraper.
    raise SystemExit(
        "Playwright is required for automatic browser refresh. Install it with:\n"
        "  py -3 -m pip install playwright\n"
        "  py -3 -m playwright install firefox"
    ) from exc

LOG = logging.getLogger("ff_browser_refresh")
ROOT = Path(__file__).resolve().parent
PROJECTS_DIR = ROOT.parent.parent
DEFAULT_OUTPUT = (
    Path(os.environ["FOREX_FACTORY_SAVED_HTML"]).expanduser()
    if os.environ.get("FOREX_FACTORY_SAVED_HTML", "").strip()
    else PROJECTS_DIR / "mvp_retail" / "data" / "forexfactory_calendar_saved.htm"
)
DEFAULT_PROFILE = (
    Path(os.environ.get("LOCALAPPDATA", Path.home()))
    / "XAUUSD"
    / "forexfactory-firefox-profile"
)


def calendar_url(timezone_name: str) -> str:
    local_now = datetime.now().astimezone()
    # Forex Factory's weekly URL uses the Monday date of the displayed week.
    monday = local_now - timedelta(days=local_now.weekday())
    week = monday.strftime("%b%d.%Y").lower()
    return f"https://www.forexfactory.com/calendar?week={week}"


def wait_for_calendar_rows(
    page,
    poll_seconds: float = 5.0,
    retry_seconds: float = 90.0,
) -> tuple[str, int]:
    last_notice = 0.0
    last_reload = time.monotonic()
    while True:
        try:
            rows = page.locator("tr.calendar__row").count()
            html = page.content()
            if rows > 0 and ("calendar__row" in html or "calendar__table" in html):
                return html, rows
        except PlaywrightTimeoutError:
            pass

        now = time.monotonic()
        if now - last_notice >= 30:
            title = ""
            try:
                title = page.title()
            except Exception:
                pass
            LOG.warning(
                "Calendar rows are not available yet (page title: %r). "
                "The last valid HTML is preserved. If a verification prompt "
                "appears, complete it in the visible browser; this script "
                "will not bypass it.",
                title,
            )
            last_notice = now

        # A challenge page can otherwise leave this process waiting forever.
        # Retry periodically, while still allowing time for a human check.
        if now - last_reload >= retry_seconds:
            LOG.warning(
                "No valid calendar after %.0f seconds; reloading the page. "
                "The previous valid HTML will remain untouched.",
                retry_seconds,
            )
            try:
                page.reload(wait_until="domcontentloaded", timeout=90_000)
            except Exception:
                LOG.exception("Retry reload failed; will try again later.")
            last_reload = time.monotonic()

        page.wait_for_timeout(int(poll_seconds * 1000))


def save_html_atomically(output: Path, html: str) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(html, encoding="utf-8")
    temporary.replace(output)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Refresh a local Forex Factory HTML snapshot using a visible browser."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--profile-dir", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--timezone", default="Europe/Chisinau")
    parser.add_argument(
        "--refresh-seconds",
        type=float,
        default=30.0,
        help="Seconds between successful calendar refreshes (default: 30).",
    )
    parser.add_argument(
        "--retry-seconds",
        type=float,
        default=90.0,
        help="Reload interval while the calendar is unavailable (default: 90).",
    )
    parser.add_argument("--browser", choices=("firefox", "chromium"), default="firefox")
    args = parser.parse_args()

    if args.refresh_seconds < 15:
        parser.error("--refresh-seconds must be at least 15 seconds.")
    if args.retry_seconds < 30:
        parser.error("--retry-seconds must be at least 30 seconds.")

    output = args.output.expanduser().resolve()
    profile_dir = args.profile_dir.expanduser().resolve()
    profile_dir.mkdir(parents=True, exist_ok=True)

    url = calendar_url(args.timezone)
    LOG.info("Output HTML: %s", output)
    LOG.info("Browser profile: %s", profile_dir)
    LOG.info("Calendar URL: %s", url)
    LOG.info("Automatic refresh interval: %.0f seconds", args.refresh_seconds)

    with sync_playwright() as playwright:
        browser_type = getattr(playwright, args.browser)
        context = browser_type.launch_persistent_context(
            user_data_dir=str(profile_dir),
            headless=False,
            timezone_id=args.timezone,
            locale="en-US",
            viewport={"width": 1440, "height": 1000},
        )
        try:
            page = context.pages[0] if context.pages else context.new_page()
            page.set_default_timeout(20_000)
            page.goto(url, wait_until="domcontentloaded", timeout=90_000)

            while True:
                html, row_count = wait_for_calendar_rows(page, retry_seconds=args.retry_seconds)
                save_html_atomically(output, html)
                LOG.info("Saved valid calendar HTML: %d calendar rows; %d bytes", row_count, len(html.encode("utf-8")))

                page.wait_for_timeout(int(args.refresh_seconds * 1000))
                try:
                    page.reload(wait_until="domcontentloaded", timeout=90_000)
                except Exception:
                    LOG.exception("Calendar page reload failed; keeping the last valid HTML and retrying.")
                    page.wait_for_timeout(10_000)
        except KeyboardInterrupt:
            LOG.info("Browser refresh stopped by user.")
        finally:
            context.close()
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=os.getenv("FF_BROWSER_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s: %(message)s",
    )
    raise SystemExit(main())
