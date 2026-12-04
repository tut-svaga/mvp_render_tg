# src/forexfactory/csv_util.py

import os
import tempfile
import pandas as pd

import logging
from .normalizer import CSV_COLUMNS

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Empty calendar placeholders must never erase an already published value.
_EMPTY_VALUES = {"", "-", "—", "–", "n/a", "na", "none", "nan"}


def _is_published_value(value) -> bool:
    if value is None or pd.isna(value):
        return False
    return str(value).strip().lower() not in _EMPTY_VALUES


def ensure_csv_header(csv_file):
    """Ensure that the CSV file exists with the proper header."""
    if not os.path.exists(csv_file):
        df = pd.DataFrame(columns=CSV_COLUMNS)
        df.to_csv(csv_file, index=False)


def read_existing_data(csv_file):
    """Read the existing CSV data and return a DataFrame with the defined columns."""
    if os.path.exists(csv_file):
        try:
            df = pd.read_csv(csv_file, dtype=str)
            for col in CSV_COLUMNS:
                if col not in df.columns:
                    df[col] = ""
            return normalize_calendar_frame(df)
        except Exception as e:
            logger.warning("Error reading CSV %s: %s", csv_file, e)
            return pd.DataFrame(columns=CSV_COLUMNS)
    return pd.DataFrame(columns=CSV_COLUMNS)


def write_data_to_csv(df: pd.DataFrame, csv_file: str):
    """Write final merged data to CSV atomically."""
    df = normalize_calendar_frame(df)
    directory = os.path.dirname(os.path.abspath(csv_file)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".forexfactory-", suffix=".csv", dir=directory)
    os.close(fd)
    try:
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, csv_file)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def normalize_calendar_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a stable, deduplicated DataFrame with the public CSV schema."""
    df = df.copy()
    for col in CSV_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    legacy_to_new = {
        "DateTime": "datetime_local",
        "Currency": "currency",
        "Impact": "impact",
        "Event": "event",
        "Actual": "actual",
        "Forecast": "forecast",
        "Previous": "previous",
    }
    new_to_legacy = {v: k for k, v in legacy_to_new.items()}
    for old, new in legacy_to_new.items():
        if old in df.columns and new in df.columns:
            df[new] = df[new].where(df[new].astype(str).str.strip().ne(""), df[old])
    for new, old in new_to_legacy.items():
        if old in df.columns and new in df.columns:
            df[old] = df[old].where(df[old].astype(str).str.strip().ne(""), df[new])
    df = df[CSV_COLUMNS].fillna("")
    for col in CSV_COLUMNS:
        df[col] = df[col].astype(str).str.strip()

    if df.empty:
        return pd.DataFrame(columns=CSV_COLUMNS)

    df["_has_detail"] = df["Detail"].ne("").astype(int)
    df = df.sort_values(
        by=["datetime_local", "DateTime", "currency", "Currency", "event", "Event", "_has_detail"],
        ascending=[True, True, True, True, True, True, True],
        kind="mergesort",
    )
    df = df.drop_duplicates(subset=["DateTime", "Currency", "Event"], keep="last")
    df = df.sort_values(by=["datetime_local", "DateTime", "currency", "event"], ascending=True, kind="mergesort")
    return df[CSV_COLUMNS].reset_index(drop=True)


def merge_new_data(existing_df, new_df):
    """
    Merge incremental calendar updates without losing existing history.

    Existing events are retained, while newly published or revised Actual,
    Forecast and Previous values replace their previous values. Empty source
    placeholders never erase a known value. Other metadata is filled when absent.
    """
    existing_df = normalize_calendar_frame(existing_df)
    new_df = normalize_calendar_frame(new_df)
    if existing_df.empty:
        return new_df

    def add_unique_key(df):
        df = df.copy()
        df["unique_key"] = (
            df["DateTime"].astype(str).str.strip() + "_" +
            df["Currency"].astype(str).str.strip() + "_" +
            df["Event"].astype(str).str.strip()
        )
        return df

    existing_df = add_unique_key(existing_df).set_index("unique_key")
    new_df = add_unique_key(new_df).set_index("unique_key")

    new_rows_list = []
    value_pairs = [
        ("Actual", "actual"),
        ("Forecast", "forecast"),
        ("Previous", "previous"),
    ]
    metadata_columns = ["Impact", "Detail", "source", "source_url", "detail_url"]

    for key, new_row in new_df.iterrows():
        if key not in existing_df.index:
            new_rows_list.append(new_row)
            continue

        # Keep both the legacy and normalized columns in sync. Non-empty values
        # from a fresh scrape are allowed to replace earlier values (including
        # a revised Previous/Actual); blank placeholders cannot erase values.
        for legacy_col, normalized_col in value_pairs:
            incoming = new_row.get(normalized_col, "") or new_row.get(legacy_col, "")
            if _is_published_value(incoming):
                value = str(incoming).strip()
                existing_df.at[key, legacy_col] = value
                existing_df.at[key, normalized_col] = value

        # Fill metadata that was not present in the original cache row.
        for col in metadata_columns:
            incoming = new_row.get(col, "")
            current = existing_df.at[key, col]
            if not _is_published_value(current) and _is_published_value(incoming):
                existing_df.at[key, col] = str(incoming).strip()

    if new_rows_list:
        existing_df = pd.concat([existing_df, pd.DataFrame(new_rows_list)])

    merged_df = existing_df.reset_index(drop=True)
    merged_df = merged_df[CSV_COLUMNS]
    return normalize_calendar_frame(merged_df)
