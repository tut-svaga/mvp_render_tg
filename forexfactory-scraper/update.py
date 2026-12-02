#!/usr/bin/env python3
"""Refresh the rolling calendar cache or backfill an explicit historical range."""
from __future__ import annotations

import argparse
import time
from datetime import date, timedelta
from pathlib import Path

from src.forexfactory.main import main as scraper_main

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DEFAULT_CACHE = PROJECT_ROOT / "data" / "forex_factory_cache.csv"
EARLIEST_SUPPORTED_DATE = date(2007, 1, 1)


def _next_month_start(value: date, months: int) -> date:
    month_index = value.year * 12 + value.month - 1 + months
    year, month_zero_based = divmod(month_index, 12)
    return date(year, month_zero_based + 1, 1)


def _run_historical_backfill(args, parser) -> int:
    if args.start is None or args.end is None:
        parser.error("--start and --end must be supplied together")
    if args.start < EARLIEST_SUPPORTED_DATE:
        parser.error("Forex Factory calendar history starts at 2007-01-01")
    if args.end < args.start:
        parser.error("--end must be greater than or equal to --start")
    if args.cache is None:
        parser.error("Historical mode requires --cache pointing to a separate output CSV")
    if args.chunk_months < 1:
        parser.error("--chunk-months must be at least 1")
    if args.pause_seconds < 0:
        parser.error("--pause-seconds must be zero or greater")

    cache = args.cache.resolve()
    cache.parent.mkdir(parents=True, exist_ok=True)
    currencies = args.currencies
    if currencies:
        currencies = [value.upper() for value in currencies]

    current = args.start
    chunk_number = 0
    while current <= args.end:
        next_start = _next_month_start(current, args.chunk_months)
        chunk_end = min(args.end, next_start - timedelta(days=1))
        chunk_number += 1

        print(
            f"[{chunk_number}] Forex Factory backfill "
            f"{current.isoformat()} -> {chunk_end.isoformat()} "
            f"(currencies: {' '.join(currencies) if currencies else 'ALL'})",
            flush=True,
        )
        command = [
            "--start", current.isoformat(),
            "--end", chunk_end.isoformat(),
            "--csv", str(cache),
            "--tz", args.timezone,
        ]
        if currencies:
            command.extend(["--keep-currencies", *currencies])

        # Each chunk is merged and written before the next one begins. If a
        # later request fails, earlier completed chunks remain in the cache.
        scraper_main(command)

        current = chunk_end + timedelta(days=1)
        if current <= args.end and args.pause_seconds:
            time.sleep(args.pause_seconds)

    print(f"Historical backfill complete: {cache}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Update the Forex Factory calendar cache or backfill historical dates."
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=None,
        help="CSV output path. Historical mode requires a separate explicit path.",
    )
    parser.add_argument("--timezone", default="Europe/Chisinau")
    parser.add_argument("--start", type=date.fromisoformat, help="Historical start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=date.fromisoformat, help="Historical end date (YYYY-MM-DD)")
    parser.add_argument(
        "--currencies",
        nargs="+",
        metavar="CODE",
        help="Historical currency filter. Omit to collect all currencies.",
    )
    parser.add_argument("--chunk-months", type=int, default=1, help="Months per saved backfill chunk")
    parser.add_argument("--pause-seconds", type=float, default=2.0, help="Pause between historical chunks")
    parser.add_argument("--past-days", type=int, default=7)
    parser.add_argument("--future-days", type=int, default=14)
    args = parser.parse_args()

    if args.start is not None or args.end is not None:
        return _run_historical_backfill(args, parser)

    if args.past_days < 0 or args.future_days < 0:
        parser.error("--past-days and --future-days must be zero or greater")

    today = date.today()
    start = today - timedelta(days=args.past_days)
    end = today + timedelta(days=args.future_days)
    cache = (args.cache or DEFAULT_CACHE).resolve()
    cache.parent.mkdir(parents=True, exist_ok=True)

    # Keep the existing production behavior unchanged: rolling window, USD only.
    return scraper_main([
        "--start", start.isoformat(),
        "--end", end.isoformat(),
        "--csv", str(cache),
        "--tz", args.timezone,
        "--keep-currencies", "USD",
    ]) or 0


if __name__ == "__main__":
    raise SystemExit(main())
