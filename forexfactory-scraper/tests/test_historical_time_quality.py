from datetime import datetime

import pandas as pd

from src.forexfactory.csv_util import normalize_calendar_frame
from src.forexfactory.normalizer import CSV_COLUMNS, normalize_event
from src.forexfactory.providers.forexfactory_html import parse_calendar_html


TZ = "Europe/Chisinau"


def test_date_only_event_does_not_become_midnight():
    event = normalize_event(
        {
            "date": "2007-01-01",
            "time": "",
            "source_time": "",
            "currency": "USD",
            "event": "Example report",
        },
        TZ,
    )

    assert event["date"] == "2007-01-01"
    assert event["DateTime"] == ""
    assert event["datetime_local"] == ""
    assert event["datetime_utc"] == ""
    assert event["time_quality"] == "DATE_ONLY"


def test_explicit_source_time_is_converted_and_raw_value_is_kept():
    event = normalize_event(
        {
            "date": "2025-01-15",
            "time": "8:30am",
            "source_time": "8:30am",
            "currency": "USD",
            "event": "CPI m/m",
            "actual": "0.2%",
            "forecast": "0.3%",
            "previous": "0.4%",
        },
        TZ,
    )

    assert event["time_quality"] == "EXPLICIT_SOURCE_TIME"
    assert event["source_time"] == "8:30am"
    assert event["datetime_local"].startswith("2025-01-15T08:30:00")
    assert event["datetime_utc"].startswith("2025-01-15T06:30:00")
    assert event["Actual"] == "0.2%"
    assert event["Forecast"] == "0.3%"
    assert event["Previous"] == "0.4%"


def test_non_clock_label_is_not_parsed_as_a_release_time():
    event = normalize_event(
        {
            "date": "2025-01-15",
            "time": "Tentative",
            "source_time": "Tentative",
            "currency": "USD",
            "event": "Example report",
        },
        TZ,
    )

    assert event["time_quality"] == "NON_CLOCK_LABEL"
    assert event["DateTime"] == ""
    assert event["date"] == "2025-01-15"


def test_sentinel_midnight_timestamp_is_not_accepted_without_source_time():
    event = normalize_event(
        {
            "DateTime": "2007-01-01T00:00:00+03:30",
            "date": "2007-01-01",
            "currency": "USD",
            "event": "Example report",
        },
        TZ,
    )

    assert event["time_quality"] == "SENTINEL_TIME"
    assert event["DateTime"] == ""
    assert event["date"] == "2007-01-01"


def test_date_only_recurrences_are_not_deduplicated_across_dates():
    rows = []
    for event_date in ("2007-01-01", "2007-02-01"):
        row = {column: "" for column in CSV_COLUMNS}
        row.update(
            {
                "date": event_date,
                "Currency": "USD",
                "currency": "USD",
                "Event": "CPI m/m",
                "event": "CPI m/m",
            }
        )
        rows.append(row)

    result = normalize_calendar_frame(pd.DataFrame(rows))
    assert len(result) == 2
    assert set(result["date"]) == {"2007-01-01", "2007-02-01"}


def test_html_parser_does_not_reuse_previous_row_time():
    html = """
    <table class="calendar__table">
      <tbody>
        <tr class="calendar__row">
          <td class="calendar__time"><span>8:30am</span></td>
          <td class="calendar__currency"><span>USD</span></td>
          <td class="calendar__event"><span>Report A</span></td>
        </tr>
        <tr class="calendar__row">
          <td class="calendar__currency"><span>USD</span></td>
          <td class="calendar__event"><span>Report B</span></td>
        </tr>
      </tbody>
    </table>
    """
    events = parse_calendar_html(
        html,
        "https://www.forexfactory.com/calendar",
        datetime(2025, 1, 15),
        TZ,
    )

    assert len(events) == 2
    assert events[0]["time_quality"] == "EXPLICIT_SOURCE_TIME"
    assert events[0]["datetime_local"]
    assert events[1]["time_quality"] == "DATE_ONLY"
    assert events[1]["datetime_local"] == ""


def test_html_parser_inherits_time_only_for_explicit_rowspan():
    html = """
    <table class="calendar__table">
      <tbody>
        <tr class="calendar__row">
          <td class="calendar__time" rowspan="2"><span>8:30am</span></td>
          <td class="calendar__currency"><span>USD</span></td>
          <td class="calendar__event"><span>Report A</span></td>
        </tr>
        <tr class="calendar__row">
          <td class="calendar__currency"><span>USD</span></td>
          <td class="calendar__event"><span>Report B</span></td>
        </tr>
      </tbody>
    </table>
    """
    events = parse_calendar_html(
        html,
        "https://www.forexfactory.com/calendar",
        datetime(2025, 1, 15),
        TZ,
    )

    assert len(events) == 2
    assert events[0]["source_time_origin"] == "cell"
    assert events[0]["time_quality"] == "EXPLICIT_SOURCE_TIME"
    assert events[1]["source_time_origin"] == "rowspan"
    assert events[1]["time_quality"] == "ROWSPAN_EXPLICIT_SOURCE_TIME"
    assert events[0]["datetime_local"] == events[1]["datetime_local"]
