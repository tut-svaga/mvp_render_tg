#!/usr/bin/env python3
"""Refresh the local Forex Factory cache from live HTML or a browser-saved page.

If FOREX_FACTORY_SAVED_HTML is set (or the default saved HTML file exists),
the scraper uses the documented saved-html provider. Otherwise it attempts the
normal public HTML provider. It never attempts to bypass Forex Factory security
verification.
"""
from __future__ import annotations

import argparse
import logging
import os
from datetime import date, timedelta
from pathlib import Path

from src.forexfactory.main import main as scraper_main

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DEFAULT_CACHE = PROJECT_ROOT / "data" / "forex_factory_cache.csv"
DEFAULT_SAVED_HTML = PROJECT_ROOT / "data" / "forexfactory_calendar_saved.html"


def main() -> int:
    parser = argparse.ArgumentParser(description="Update the shared Forex Factory calendar cache.")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--past-days", type=int, default=0)
    parser.add_argument("--future-days", type=int, default=1)
    parser.add_argument("--timezone", default="Europe/Chisinau")
    parser.add_argument("--currencies", nargs="+", default=None,
                        help="Optional currency filter. Default: all currencies.")
    parser.add_argument("--saved-html", type=Path, default=None,
                        help="Parse an HTML page saved from the browser instead of requesting Forex Factory.")
    parser.add_argument("--force-online", action="store_true",
                        help="Ignore saved HTML and request the public calendar HTML provider.")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    if args.past_days < 0 or args.future_days < 0:
        parser.error("--past-days and --future-days must be zero or greater")

    saved_html_value = (
        args.saved_html
        or (Path(os.environ["FOREX_FACTORY_SAVED_HTML"]) if os.environ.get("FOREX_FACTORY_SAVED_HTML", "").strip() else None)
        or DEFAULT_SAVED_HTML
    )

    common = ["--csv", str(args.cache.resolve()), "--tz", args.timezone]
    if args.debug:
        common.append("--debug")

    if not args.force_online and saved_html_value.is_file():
        logging.getLogger(__name__).info("Using browser-saved Forex Factory HTML: %s", saved_html_value)
        command = [
            "--provider", "saved-html",
            "--input", str(saved_html_value.resolve()),
            *common,
        ]
    else:
        today = date.today()
        start = today - timedelta(days=args.past_days)
        end = today + timedelta(days=args.future_days)
        command = [
            "--start", start.isoformat(),
            "--end", end.isoformat(),
            *common,
        ]
        if args.currencies:
            command.extend(["--keep-currencies", *[currency.upper() for currency in args.currencies]])
        logging.getLogger(__name__).info(
            "Refreshing %s through %s; currencies=%s",
            start.isoformat(),
            end.isoformat(),
            ", ".join(args.currencies) if args.currencies else "ALL",
        )

    return scraper_main(command) or 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raise SystemExit(main())
