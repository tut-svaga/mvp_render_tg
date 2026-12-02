from datetime import datetime
import unittest

import pandas as pd

from src.forexfactory.csv_util import normalize_calendar_frame
from src.forexfactory.normalizer import CSV_COLUMNS, normalize_event
from src.forexfactory.providers.forexfactory_html import parse_calendar_html


TZ = "Europe/Chisinau"


class HistoricalTimeQualityTests(unittest.TestCase):
    def test_date_only_event_does_not_become_midnight(self):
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

        self.assertEqual(event["date"], "2007-01-01")
        self.assertEqual(event["DateTime"], "")
        self.assertEqual(event["datetime_local"], "")
        self.assertEqual(event["datetime_utc"], "")
        self.assertEqual(event["time_quality"], "DATE_ONLY")

    def test_explicit_source_time_is_converted_and_raw_value_is_kept(self):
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

        self.assertEqual(event["time_quality"], "EXPLICIT_SOURCE_TIME")
        self.assertEqual(event["source_time"], "8:30am")
        self.assertTrue(event["datetime_local"].startswith("2025-01-15T08:30:00"))
        self.assertTrue(event["datetime_utc"].startswith("2025-01-15T06:30:00"))
        self.assertEqual(event["Actual"], "0.2%")
        self.assertEqual(event["Forecast"], "0.3%")
        self.assertEqual(event["Previous"], "0.4%")

    def test_non_clock_label_is_not_parsed_as_a_release_time(self):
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

        self.assertEqual(event["time_quality"], "NON_CLOCK_LABEL")
        self.assertEqual(event["DateTime"], "")
        self.assertEqual(event["date"], "2025-01-15")

    def test_sentinel_midnight_timestamp_is_not_accepted_without_source_time(self):
        event = normalize_event(
            {
                "DateTime": "2007-01-01T00:00:00+03:30",
                "date": "2007-01-01",
                "currency": "USD",
                "event": "Example report",
            },
            TZ,
        )

        self.assertEqual(event["time_quality"], "SENTINEL_TIME")
        self.assertEqual(event["DateTime"], "")
        self.assertEqual(event["date"], "2007-01-01")

    def test_date_only_recurrences_are_not_deduplicated_across_dates(self):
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
        self.assertEqual(len(result), 2)
        self.assertEqual(set(result["date"]), {"2007-01-01", "2007-02-01"})

    def test_html_parser_does_not_reuse_previous_row_time(self):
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

        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["time_quality"], "EXPLICIT_SOURCE_TIME")
        self.assertTrue(events[0]["datetime_local"])
        self.assertEqual(events[1]["time_quality"], "DATE_ONLY")
        self.assertEqual(events[1]["datetime_local"], "")

    def test_html_parser_inherits_time_only_for_explicit_rowspan(self):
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

        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["source_time_origin"], "cell")
        self.assertEqual(events[0]["time_quality"], "EXPLICIT_SOURCE_TIME")
        self.assertEqual(events[1]["source_time_origin"], "rowspan")
        self.assertEqual(events[1]["time_quality"], "ROWSPAN_EXPLICIT_SOURCE_TIME")
        self.assertEqual(events[0]["datetime_local"], events[1]["datetime_local"])


if __name__ == "__main__":
    unittest.main()
