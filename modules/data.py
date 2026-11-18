"""Download, normalize and audit ViClickbait-2025."""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from modules.preprocess import has_source_suffix, strip_source_suffix

AGGREGATOR_SOURCES = {"Báo Mới"}  # re-posts other outlets' articles; keep the original outlet's copy
# VietNamNet writes dates as "Chủ Nhật, 22/06/2025 - 12:23" (local time, no timezone).
_VN_DATETIME = re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4})(?:\s*-\s*(\d{1,2}):(\d{2}))?")


RAW_COLUMNS = {
    "id",
    "url",
    "title",
    "lead_paragraph",
    "category",
    "publish_datetime",
    "source",
    "thumbnail_url",
    "label",
}
REQUIRED_COLUMNS = {"record_id", "title", "label"}
LABEL_MAP = {
    "clickbait": 1,
    "non-clickbait": 0,
    "non_clickbait": 0,
    "nonclickbait": 0,
    "0": 0,
    "1": 1,
}


def download_file(url: str, destination: str | Path, force: bool = False) -> dict[str, Any]:
    """Download a public file with a small manifest for reproducibility."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0 and not force:
        return {
            "url": url,
            "path": str(destination),
            "downloaded": False,
            "sha256": sha256_file(destination),
            "bytes": destination.stat().st_size,
        }
    request = urllib.request.Request(url, headers={"User-Agent": "ViClickbait-2025-reproducible-pipeline/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response, destination.open("wb") as output:
        output.write(response.read())
    if destination.stat().st_size == 0:
        raise ValueError(f"Downloaded file is empty: {destination}")
    return {
        "url": url,
        "path": str(destination),
        "downloaded": True,
        "sha256": sha256_file(destination),
        "bytes": destination.stat().st_size,
    }


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_column_name(name: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9]+", "_", str(name).strip().lower()).strip("_")
    aliases = {
        "id": "record_id",
        "article_id": "record_id",
        "record_id": "record_id",
        "headline": "title",
        "text": "title",
        "published_at": "publish_datetime",
        "published_datetime": "publish_datetime",
        "date": "publish_datetime",
        "outlet": "source",
        "label_name": "label",
        "target": "label",
    }
    return aliases.get(name, name)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names and preserve a copy of the original names in attrs."""
    original = list(df.columns)
    normalized = [normalize_column_name(column) for column in original]
    if len(normalized) != len(set(normalized)):
        raise ValueError(f"Column normalization creates duplicates: {normalized}")
    result = df.copy()
    result.columns = normalized
    result.attrs["original_columns"] = original
    return result


def normalize_label(value: Any) -> int | None:
    if pd.isna(value):
        return None
    key = str(value).strip().lower().replace(" ", "-")
    if key in LABEL_MAP:
        return LABEL_MAP[key]
    try:
        numeric = int(float(key))
        return numeric if numeric in (0, 1) else None
    except ValueError:
        return None


def normalize_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip().casefold()


def title_key(value: Any) -> str:
    """Duplicate key: the headline without the publisher suffix, whitespace/case normalized."""
    if pd.isna(value):
        return ""
    return normalize_text(strip_source_suffix(re.sub(r"\s+", " ", str(value)).strip()))


def parse_publish_datetime(values: pd.Series) -> pd.Series:
    """Parse the mixed date formats of the dataset to UTC.

    The column mixes ISO strings ('...T07:12:00.000Z', '...T10:00:46+07:00'), which need
    format="mixed" (the default parser drops ~1,050 of them), and Vietnamese strings
    ('Chủ Nhật, 22/06/2025 - 12:23'), which are read as Asia/Ho_Chi_Minh local time.
    """
    if pd.api.types.is_datetime64_any_dtype(values):
        return pd.to_datetime(values, utc=True)
    parsed = pd.to_datetime(values, errors="coerce", utc=True, format="mixed")
    for index in parsed.index[parsed.isna() & values.notna()]:
        match = _VN_DATETIME.search(str(values[index]))
        if match:
            day, month, year, hour, minute = match.groups()
            local = pd.Timestamp(int(year), int(month), int(day), int(hour or 0), int(minute or 0))
            parsed[index] = local.tz_localize("Asia/Ho_Chi_Minh").tz_convert("UTC")
    return parsed


def _missing_counts(df: pd.DataFrame) -> dict[str, int]:
    return {
        column: int(df[column].isna().sum() + df[column].map(lambda value: isinstance(value, str) and not value.strip()).sum())
        for column in df.columns
    }


def read_and_audit(path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read CSV, validate schema/labels and return the normalized clean dataset."""
    raw = pd.read_csv(path, encoding="utf-8-sig")
    raw_columns = {normalize_column_name(column) for column in raw.columns}
    expected_normalized_columns = {normalize_column_name(column) for column in RAW_COLUMNS}
    df = normalize_columns(raw)
    missing_required = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing_required:
        raise ValueError(f"Missing required columns after normalization: {missing_required}")

    report: dict[str, Any] = {
        "source_path": str(path),
        "raw_rows": int(len(df)),
        "raw_columns": list(raw.columns),
        "normalized_columns": list(df.columns),
        "expected_normalized_columns": sorted(expected_normalized_columns),
        "missing_expected_columns": sorted(expected_normalized_columns - raw_columns),
        "extra_columns": sorted(raw_columns - expected_normalized_columns),
        "missing_by_column": _missing_counts(df),
        "label_values_before_normalization": sorted(df["label"].dropna().astype(str).unique().tolist()),
    }

    df["record_id"] = df["record_id"].astype("string").str.strip()
    for column in ("title", "lead_paragraph", "category", "source", "url", "thumbnail_url"):
        if column in df.columns:
            df[column] = df[column].fillna("").astype(str).map(lambda value: re.sub(r"\s+", " ", value).strip())
    df["label"] = df["label"].map(normalize_label).astype("Int64")
    raw_dates = df["publish_datetime"] if "publish_datetime" in df else pd.Series(pd.NA, index=df.index)
    df["publish_datetime"] = parse_publish_datetime(raw_dates)
    report["publish_datetime_unparsed"] = int((df["publish_datetime"].isna() & raw_dates.notna()).sum())
    # text_key ignores the publisher suffix, so a Báo Mới re-post and the original article collide.
    df["text_key"] = df["title"].map(title_key)
    df["url_key"] = df.get("url", pd.Series(index=df.index, dtype="object")).map(normalize_text)

    unknown_label_rows = int(df["label"].isna().sum())
    missing_title_rows = int(df["title"].eq("").sum())
    duplicate_id_rows = int(df["record_id"].duplicated(keep="first").sum())
    duplicate_url_rows = int((df["url_key"].ne("") & df["url_key"].duplicated(keep="first")).sum())
    exact_title = df["title"].map(normalize_text)
    duplicate_text_rows = int((exact_title.ne("") & exact_title.duplicated(keep="first")).sum())
    report["unknown_label_rows"] = unknown_label_rows
    report["missing_title_rows"] = missing_title_rows
    report["duplicate_rows"] = {
        "record_id": duplicate_id_rows,
        "url": duplicate_url_rows,
        "title_exact": duplicate_text_rows,
    }

    invalid = df["label"].isna() | df["record_id"].eq("") | df["title"].eq("")
    duplicate = df["record_id"].duplicated(keep="first")
    if "url_key" in df:
        duplicate = duplicate | (df["url_key"].ne("") & df["url_key"].duplicated(keep="first"))

    # Same headline (after removing the publisher suffix) appearing more than once:
    #  - labels agree    -> keep one copy, preferring the original outlet over the aggregator;
    #  - labels disagree -> drop every copy (annotation conflict, no reliable ground truth).
    has_text = df["text_key"].ne("") & df["label"].notna()
    labels_per_key = df.loc[has_text].groupby("text_key")["label"].nunique()
    conflict_keys = set(labels_per_key.index[labels_per_key > 1])
    label_conflict = df["text_key"].isin(conflict_keys)
    is_aggregator = df["source"].isin(AGGREGATOR_SOURCES) if "source" in df else pd.Series(False, index=df.index)
    preferred_order = df.assign(_aggregator=is_aggregator).sort_values("_aggregator", kind="stable").index
    duplicate_text = df.loc[preferred_order, "text_key"].duplicated(keep="first").reindex(df.index) & has_text
    duplicate = duplicate | (duplicate_text & ~label_conflict)

    report["duplicate_rows"]["title_ignoring_source_suffix"] = int(duplicate_text.sum())
    report["label_conflict_groups"] = len(conflict_keys)
    report["label_conflict_rows_removed"] = int(label_conflict.sum())
    report["label_conflict_examples"] = (
        df.loc[label_conflict, ["text_key", "record_id", "source", "label", "title"]].sort_values(["text_key", "record_id"])
          .drop(columns="text_key")
          .assign(label=lambda d: d["label"].astype(int)).head(14).to_dict("records")
    )
    report["titles_with_source_suffix"] = int(df["title"].map(has_source_suffix).sum())
    removed = invalid | duplicate | label_conflict
    report["rows_removed_before_split"] = int(removed.sum())
    report["rows_after_cleaning"] = int((~removed).sum())

    clean = df.loc[~removed].copy()
    clean["label"] = clean["label"].astype(int)
    clean["label_name"] = clean["label"].map({0: "non-clickbait", 1: "clickbait"})
    clean = clean.reset_index(drop=True)
    clean.insert(0, "dataset_index", clean.index.astype(int))
    report["label_distribution_after_cleaning"] = {
        str(key): int(value) for key, value in clean["label"].value_counts().sort_index().items()
    }
    report["class_ratio_clickbait"] = float(clean["label"].mean()) if len(clean) else None
    report["text_key_unique_after_cleaning"] = bool(clean["text_key"].is_unique)
    return clean, report


def save_clean_dataset(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    output = df.copy()
    output["publish_datetime"] = output["publish_datetime"].map(lambda value: value.isoformat() if not pd.isna(value) else "")
    output.to_csv(path, index=False, encoding="utf-8-sig")


def write_json(payload: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
