from __future__ import annotations

import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Iterable

from dateutil import parser as date_parser
from dateutil.tz import gettz


NORMALIZED_COLUMNS = [
    "date",
    "time",
    "datetime_local",
    "datetime_utc",
    "currency",
    "impact",
    "event",
    "actual",
    "forecast",
    "previous",
    "source",
    "source_url",
    "detail_url",
    "source_time",
    "source_time_origin",
    "source_datetime_raw",
    "time_quality",
]

LEGACY_COLUMNS = ["DateTime", "Currency", "Impact", "Event", "Actual", "Forecast", "Previous", "Detail"]
CSV_COLUMNS = LEGACY_COLUMNS + NORMALIZED_COLUMNS

_CLOCK_RE = re.compile(
    r"(?<!\d)(\d{1,2}):([0-5]\d)(?::([0-5]\d))?\s*(am|pm)?(?!\w)",
    re.IGNORECASE,
)


def clean(value) -> str:
    return "" if value is None else str(value).strip()


def _has_explicit_clock(value: str | None) -> bool:
    return bool(_CLOCK_RE.search(clean(value)))


def _clock_is_sentinel(value: str | None) -> bool:
    match = _CLOCK_RE.search(clean(value))
    if not match:
        return False
    hour = int(match.group(1))
    minute = int(match.group(2))
    second = int(match.group(3) or 0)
    meridiem = (match.group(4) or "").lower()
    if meridiem:
        hour %= 12
        if meridiem == "pm":
            hour += 12
    return (hour, minute, second) in {(0, 0, 0), (23, 59, 59)}


def _parse_date(value: str | None):
    text = clean(value)
    if not text:
        return None
    try:
        return date_parser.parse(text)
    except (ValueError, TypeError, OverflowError):
        return None


def parse_event_datetime(
    value: str | None,
    tzname: str,
    *,
    date_value: str | None = None,
    time_value: str | None = None,
) -> datetime | None:
    """
    Parse an event timestamp only when its source contains an explicit clock time.

    A date-only event is deliberately left without a datetime. It must not be
    converted to midnight because that would fabricate an intraday release time.
    """
    raw_datetime = clean(value)
    raw_time = clean(time_value)
    tz = gettz(tzname)
    if tz is None:
        raise ValueError(f"Unknown timezone: {tzname}")

    try:
        if raw_time and _has_explicit_clock(raw_time):
            date_text = clean(date_value)
            parse_text = f"{date_text} {raw_time}" if date_text else raw_datetime
            if not parse_text:
                return None
            dt = date_parser.parse(parse_text)
        elif raw_datetime and _has_explicit_clock(raw_datetime) and not _clock_is_sentinel(raw_datetime):
            dt = date_parser.parse(raw_datetime)
        else:
            return None
    except (ValueError, TypeError, OverflowError):
        return None

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=tz)
    return dt.astimezone(tz)


def normalize_event(raw: dict, tzname: str, default_source: str = "") -> dict:
    raw_date = clean(raw.get("date") or raw.get("Date"))
    raw_datetime = clean(
        raw.get("datetime")
        or raw.get("date_iso")
        or raw.get("DateTime")
        or raw.get("datetime_local")
    )
    if not raw_datetime and "T" in raw_date:
        raw_datetime = raw_date

    # source_time must come from the original calendar cell. A previously
    # normalized time column alone is not proof that the source showed a time.
    source_time = clean(raw.get("source_time"))
    source_time_origin = clean(raw.get("source_time_origin"))
    if not source_time and not raw_datetime:
        source_time = clean(raw.get("time") or raw.get("Time"))

    has_source_clock = bool(source_time and _has_explicit_clock(source_time))
    has_raw_clock = bool(raw_datetime and _has_explicit_clock(raw_datetime))
    if has_source_clock:
        time_quality = (
            "ROWSPAN_EXPLICIT_SOURCE_TIME"
            if source_time_origin == "rowspan"
            else "EXPLICIT_SOURCE_TIME"
        )
        if not source_time_origin:
            source_time_origin = "cell"
    elif source_time:
        time_quality = "NON_CLOCK_LABEL"
    elif has_raw_clock and _clock_is_sentinel(raw_datetime):
        time_quality = "SENTINEL_TIME"
    elif has_raw_clock:
        time_quality = "TIMESTAMP_UNVERIFIED"
    elif raw_date or raw_datetime:
        time_quality = "DATE_ONLY"
    else:
        time_quality = "MISSING_DATE"

    dt = parse_event_datetime(
        raw_datetime,
        tzname,
        date_value=raw_date,
        time_value=source_time if has_source_clock else None,
    ) if has_source_clock else None
    if has_source_clock and dt is None:
        time_quality = "INVALID_SOURCE_TIME"

    parsed_date = _parse_date(raw_date) or _parse_date(raw_datetime)
    date = dt.date().isoformat() if dt else (parsed_date.date().isoformat() if parsed_date else raw_date)
    datetime_local = dt.isoformat() if dt else ""
    datetime_utc = dt.astimezone(timezone.utc).isoformat() if dt else ""
    time = dt.strftime("%H:%M:%S") if dt else source_time

    currency = clean(raw.get("currency") or raw.get("country") or raw.get("Country") or raw.get("Currency")).upper()
    impact = clean(raw.get("impact") or raw.get("Impact"))
    event = clean(raw.get("event") or raw.get("title") or raw.get("Title") or raw.get("Event"))
    actual = clean(raw.get("actual") or raw.get("Actual"))
    forecast = clean(raw.get("forecast") or raw.get("Forecast"))
    previous = clean(raw.get("previous") or raw.get("Previous"))
    detail = clean(raw.get("detail") or raw.get("Detail"))
    source_url = clean(raw.get("source_url") or raw.get("url") or raw.get("URL"))
    detail_url = clean(raw.get("detail_url") or source_url)
    source = clean(raw.get("source") or default_source)

    return {
        "DateTime": datetime_local,
        "Currency": currency,
        "Impact": impact,
        "Event": event,
        "Actual": actual,
        "Forecast": forecast,
        "Previous": previous,
        "Detail": detail,
        "date": date,
        "time": time,
        "datetime_local": datetime_local,
        "datetime_utc": datetime_utc,
        "currency": currency,
        "impact": impact,
        "event": event,
        "actual": actual,
        "forecast": forecast,
        "previous": previous,
        "source": source,
        "source_url": source_url,
        "detail_url": detail_url,
        "source_time": source_time,
        "source_time_origin": source_time_origin,
        "source_datetime_raw": raw_datetime,
        "time_quality": time_quality,
    }


def normalize_events(events: Iterable[dict], tzname: str, default_source: str = "") -> list[dict]:
    return [normalize_event(event, tzname, default_source=default_source) for event in events]


def event_in_range(event: dict, start_date: datetime, end_date: datetime) -> bool:
    parsed_date = _parse_date(event.get("date"))
    if parsed_date is None:
        parsed_date = _parse_date(event.get("datetime_local") or event.get("DateTime"))
    if parsed_date is None:
        return False
    return start_date.date() <= parsed_date.date() <= end_date.date()


def parse_ics_datetime(value: str, tzname: str) -> datetime | None:
    value = clean(value)
    if not value:
        return None
    try:
        if value.endswith("Z"):
            return datetime.strptime(value, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).astimezone(gettz(tzname))
        return datetime.strptime(value, "%Y%m%dT%H%M%S").replace(tzinfo=gettz(tzname))
    except ValueError:
        try:
            return parsedate_to_datetime(value).astimezone(gettz(tzname))
        except Exception:
            return None
