#!/usr/bin/env python3
"""Refresh a short rolling Forex Factory calendar window into the parent project's cache.

The default is all currencies. The previous wrapper hard-coded USD and silently
discarded GBP/EUR/CAD/etc., which made it unusable for the Stage E all-report model.
"""
from __future__ import annotations

import argparse
import logging
from datetime import date, timedelta
from pathlib import Path

from src.forexfactory.main import main as scraper_main

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DEFAULT_CACHE = PROJECT_ROOT / "data" / "forex_factory_cache.csv"


def main() -> int:
    parser = argparse.ArgumentParser(description="Update the shared Forex Factory calendar cache.")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument(
        "--past-days",
        type=int,
        default=1,
        help="Days before today to refresh (default: 1; existing older cache rows are preserved).",
    )
    parser.add_argument(
        "--future-days",
        type=int,
        default=1,
        help="Days after today to refresh (default: 1; keeps the live request window short).",
    )
    parser.add_argument("--timezone", default="Europe/Chisinau")
    parser.add_argument(
        "--currencies",
        nargs="+",
        default=None,
        help="Optional currency filter, e.g. USD GBP EUR CAD. Default: all currencies.",
    )
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    if args.past_days < 0 or args.future_days < 0:
        parser.error("--past-days and --future-days must be zero or greater")

    today = date.today()
    start = today - timedelta(days=args.past_days)
    end = today + timedelta(days=args.future_days)

    command = [
        "--start", start.isoformat(),
        "--end", end.isoformat(),
        "--csv", str(args.cache.resolve()),
        "--tz", args.timezone,
    ]
    if args.currencies:
        command.extend(["--keep-currencies", *[currency.upper() for currency in args.currencies]])
    if args.debug:
        command.append("--debug")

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
