#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


ALLOWED_CURRENCIES = {"AUD", "CAD", "CHF", "CNY", "EUR", "GBP", "JPY", "NZD", "USD", "ALL"}
VALUE_FIELDS = ("Actual", "Forecast", "Previous")
MISSING_TOKENS = {"", "-", "—", "–", "n/a", "na", "none", "null", "nan"}
NUMERIC_RE = re.compile(r"^[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?$")
SUFFIX_RE = re.compile(r"^[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?\s*[KMB]$", re.IGNORECASE)


def value_kind(value: str) -> str:
    text = str(value or "").strip()
    if text.lower() in MISSING_TOKENS:
        return "missing"
    if "%" in text:
        return "percentage"
    if SUFFIX_RE.fullmatch(text):
        return "number_with_suffix"
    if NUMERIC_RE.fullmatch(text):
        return "plain_number"
    if "|" in text or "/" in text:
        return "composite"
    return "other_text"


def add_issue(issues: list[dict], row_number: int, code: str, value: str = "") -> None:
    issues.append({"source_row": row_number, "issue": code, "value": value})


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit a Forex Factory historical cache without rewriting source values."
    )
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--expected-start", default="2007-01-01")
    parser.add_argument("--expected-end", required=True)
    args = parser.parse_args()

    if not args.csv.is_file():
        parser.error(f"CSV does not exist: {args.csv}")

    df = pd.read_csv(args.csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    issues: list[dict] = []

    required = [
        "date", "time", "datetime_local", "datetime_utc", "currency", "event",
        "actual", "forecast", "previous", "source_time", "source_time_origin",
        "source_datetime_raw", "time_quality",
    ]
    missing_columns = [column for column in required if column not in df.columns]
    if missing_columns:
        parser.error("Missing required columns: " + ", ".join(missing_columns))

    total_rows = len(df)
    date_values = pd.to_datetime(df["date"], errors="coerce")
    date_invalid = date_values.isna()
    for index in df.index[date_invalid]:
        add_issue(issues, int(index) + 2, "INVALID_OR_MISSING_DATE", str(df.at[index, "date"]))

    date_outside = (
        date_values.notna()
        & (
            (date_values < pd.Timestamp(args.expected_start))
            | (date_values > pd.Timestamp(args.expected_end))
        )
    )
    for index in df.index[date_outside]:
        add_issue(issues, int(index) + 2, "DATE_OUTSIDE_REQUESTED_RANGE", str(df.at[index, "date"]))

    quality = df["time_quality"].fillna("").astype(str).str.strip()
    local_text = df["datetime_local"].fillna("").astype(str).str.strip()
    utc_text = df["datetime_utc"].fillna("").astype(str).str.strip()
    source_time = df["source_time"].fillna("").astype(str).str.strip()

    local_parsed = pd.to_datetime(local_text.replace("", pd.NA), utc=True, errors="coerce")
    utc_parsed = pd.to_datetime(utc_text.replace("", pd.NA), utc=True, errors="coerce")

    exact_mask = quality.isin(["EXPLICIT_SOURCE_TIME", "ROWSPAN_EXPLICIT_SOURCE_TIME"])
    for index in df.index[exact_mask & (source_time.eq("") | local_text.eq("") | utc_text.eq(""))]:
        add_issue(issues, int(index) + 2, "EXPLICIT_TIME_MISSING_TIMESTAMP_FIELDS")

    non_exact_with_timestamp = (~exact_mask) & (local_text.ne("") | utc_text.ne(""))
    for index in df.index[non_exact_with_timestamp]:
        add_issue(
            issues,
            int(index) + 2,
            "NON_EXACT_TIME_HAS_TIMESTAMP",
            str(df.at[index, "time_quality"]),
        )

    invalid_local = local_text.ne("") & local_parsed.isna()
    for index in df.index[invalid_local]:
        add_issue(issues, int(index) + 2, "INVALID_LOCAL_TIMESTAMP", str(df.at[index, "datetime_local"]))

    invalid_utc = utc_text.ne("") & utc_parsed.isna()
    for index in df.index[invalid_utc]:
        add_issue(issues, int(index) + 2, "INVALID_UTC_TIMESTAMP", str(df.at[index, "datetime_utc"]))

    both_timestamps = local_parsed.notna() & utc_parsed.notna()
    mismatched_utc = both_timestamps & (local_parsed != utc_parsed)
    for index in df.index[mismatched_utc]:
        add_issue(issues, int(index) + 2, "LOCAL_UTC_INSTANT_MISMATCH")

    # Compare the date component in the displayed local timestamp, not its
    # UTC-converted date (which can legitimately fall on the previous day).
    local_date_text = local_text.str.slice(0, 10)
    date_text = date_values.dt.strftime("%Y-%m-%d").astype("string")
    mismatched_dates = local_text.ne("") & date_text.notna() & (local_date_text != date_text)
    for index in df.index[mismatched_dates]:
        add_issue(
            issues,
            int(index) + 2,
            "LOCAL_TIMESTAMP_DATE_DIFFERS_FROM_EVENT_DATE",
            f"{df.at[index, 'date']} / {df.at[index, 'datetime_local']}",
        )

    currencies = df["currency"].fillna("").astype(str).str.strip().str.upper()
    bad_currency = ~currencies.isin(ALLOWED_CURRENCIES)
    for index in df.index[bad_currency]:
        add_issue(issues, int(index) + 2, "MISSING_OR_UNKNOWN_CURRENCY", str(df.at[index, "currency"]))

    events = df["event"].fillna("").astype(str).str.strip()
    for index in df.index[events.eq("")]:
        add_issue(issues, int(index) + 2, "MISSING_EVENT_NAME")

    quality_counts = quality.replace("", "<EMPTY>").value_counts().to_dict()
    currency_counts = currencies.replace("", "<EMPTY>").value_counts().to_dict()

    source_time_labels = df["source_time"].fillna("").astype(str).str.strip()
    suspicious_time_tokens = {"000000", "0000", "00:00:00", "23:59:59", "235959"}
    suspicious_time_mask = source_time_labels.str.lower().isin(suspicious_time_tokens)
    for index in df.index[suspicious_time_mask]:
        add_issue(
            issues,
            int(index) + 2,
            "SUSPICIOUS_SENTINEL_TIME_LABEL",
            str(df.at[index, "source_time"]),
        )

    midnight_mask = exact_mask & source_time_labels.str.lower().isin({"12:00am", "12:00:00am", "00:00", "00:00:00"})
    end_of_day_mask = exact_mask & source_time_labels.str.lower().isin({"11:59pm", "11:59:00pm", "23:59", "23:59:00"})
    for index in df.index[midnight_mask]:
        add_issue(issues, int(index) + 2, "EXPLICIT_MIDNIGHT_NEEDS_SPOT_CHECK", str(df.at[index, "source_time"]))
    for index in df.index[end_of_day_mask]:
        add_issue(issues, int(index) + 2, "EXPLICIT_END_OF_DAY_NEEDS_SPOT_CHECK", str(df.at[index, "source_time"]))

    value_profiles = []
    value_summary = {}
    for field in VALUE_FIELDS:
        if field not in df.columns:
            value_summary[field] = {"column_present": False}
            continue
        kinds = df[field].map(value_kind)
        counts = kinds.value_counts().to_dict()
        value_summary[field] = {
            "column_present": True,
            "non_missing": int((kinds != "missing").sum()),
            "missing": int((kinds == "missing").sum()),
            "raw_format_counts": counts,
        }
        for kind, count in counts.items():
            value_profiles.append({"field": field, "raw_format": kind, "rows": int(count)})

    series_profiles = []
    coverage_rows = []
    if all(column in df.columns for column in ("currency", "event")):
        series_group = df.assign(
            __currency=currencies,
            __event=events,
        ).groupby(["__currency", "__event"], dropna=False, sort=True)
        for (series_currency, series_event), group in series_group:
            coverage = {
                "currency": series_currency,
                "event": series_event,
                "rows": int(len(group)),
            }
            for field in VALUE_FIELDS:
                kinds = group[field].map(value_kind)
                coverage[f"{field.lower()}_present"] = int((kinds != "missing").sum())
                coverage[f"{field.lower()}_missing"] = int((kinds == "missing").sum())
                for kind, count in kinds.value_counts().items():
                    series_profiles.append({
                        "currency": series_currency,
                        "event": series_event,
                        "field": field,
                        "raw_format": kind,
                        "rows": int(count),
                        "sample_raw_value": str(group.loc[kinds.eq(kind), field].iloc[0])[:80],
                    })
            coverage_rows.append(coverage)

    pd.DataFrame(series_profiles).to_csv(
        args.output_dir / "series_value_profiles.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(coverage_rows).to_csv(
        args.output_dir / "series_value_coverage.csv", index=False, encoding="utf-8-sig"
    )

    # Deterministic source-check candidates: up to three rows per year, with
    # exact source times and as many reported values as possible.
    dated_rows = df.loc[date_values.notna()].copy()
    dated_rows["__year"] = date_values.loc[date_values.notna()].dt.year
    dated_rows["__exact_time"] = dated_rows["time_quality"].isin(
        ["EXPLICIT_SOURCE_TIME", "ROWSPAN_EXPLICIT_SOURCE_TIME"]
    )
    for field in VALUE_FIELDS:
        dated_rows[f"__{field.lower()}_present"] = dated_rows[field].map(value_kind).ne("missing")
    dated_rows["__value_count"] = sum(
        dated_rows[f"__{field.lower()}_present"].astype(int) for field in VALUE_FIELDS
    )
    dated_rows = dated_rows.sort_values(
        ["__year", "__exact_time", "__value_count", "currency", "event"],
        ascending=[True, False, False, True, True],
        kind="mergesort",
    )
    spot_check_columns = [
        column for column in [
            "date", "time", "datetime_local", "datetime_utc", "time_quality",
            "source_time_origin", "currency", "impact", "event", "actual",
            "forecast", "previous", "source_url", "detail_url",
        ] if column in dated_rows.columns
    ]
    spot_checks = (
        dated_rows.groupby("__year", group_keys=False, sort=True)
        .head(3)[spot_check_columns]
        if not dated_rows.empty else pd.DataFrame(columns=spot_check_columns)
    )
    spot_checks.to_csv(
        args.output_dir / "source_spot_check_candidates.csv",
        index=False,
        encoding="utf-8-sig",
    )

    key_time = local_text.where(local_text.ne(""), df["date"].astype(str) + "|" + df["time"].astype(str))
    duplicate_frame = pd.DataFrame(
        {
            "key": key_time + "|" + currencies + "|" + events,
        }
    )
    duplicate_counts = duplicate_frame["key"].value_counts()
    duplicate_keys = duplicate_counts[duplicate_counts > 1]
    for key, count in duplicate_keys.items():
        indexes = duplicate_frame.index[duplicate_frame["key"].eq(key)]
        for index in indexes:
            add_issue(issues, int(index) + 2, "DUPLICATE_EVENT_KEY", f"{count} rows")

    issues_df = pd.DataFrame(issues, columns=["source_row", "issue", "value"])
    issues_df.to_csv(args.output_dir / "audit_issues.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(value_profiles).to_csv(
        args.output_dir / "value_profiles.csv", index=False, encoding="utf-8-sig"
    )

    date_valid = date_values.dropna()
    summary = {
        "source_csv": str(args.csv.resolve()),
        "total_rows": total_rows,
        "date_min": date_valid.min().date().isoformat() if not date_valid.empty else None,
        "date_max": date_valid.max().date().isoformat() if not date_valid.empty else None,
        "invalid_or_missing_dates": int(date_invalid.sum()),
        "dates_outside_requested_range": int(date_outside.sum()),
        "time_quality_counts": {str(k): int(v) for k, v in quality_counts.items()},
        "exact_source_time_rows": int(exact_mask.sum()),
        "time_origin_counts": {
            str(k): int(v)
            for k, v in df["source_time_origin"].fillna("").astype(str).replace("", "<EMPTY>").value_counts().items()
        },
        "date_only_rows": int(quality.eq("DATE_ONLY").sum()),
        "sentinel_time_rows": int(quality.eq("SENTINEL_TIME").sum()),
        "suspicious_sentinel_time_labels": int(suspicious_time_mask.sum()),
        "explicit_midnight_times_needing_spot_check": int(midnight_mask.sum()),
        "explicit_end_of_day_times_needing_spot_check": int(end_of_day_mask.sum()),
        "invalid_source_time_rows": int(quality.eq("INVALID_SOURCE_TIME").sum()),
        "rows_with_missing_or_unknown_currency": int(bad_currency.sum()),
        "currency_counts": {str(k): int(v) for k, v in currency_counts.items()},
        "rows_with_missing_event_name": int(events.eq("").sum()),
        "local_utc_instant_mismatches": int(mismatched_utc.sum()),
        "local_timestamp_date_mismatches": int(mismatched_dates.sum()),
        "duplicate_event_groups": int(len(duplicate_keys)),
        "value_fields": value_summary,
        "issue_rows": int(len(issues_df)),
        "limitations": [
            "This audit checks internal structure and consistency, not independent agreement with Forex Factory.",
            "Actual, Forecast, and Previous are kept as raw strings; their numeric semantics must be interpreted per report series.",
            "An explicit source time still requires a timezone spot-check against the Forex Factory page before M1 analysis.",
        ],
    }
    (args.output_dir / "audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
