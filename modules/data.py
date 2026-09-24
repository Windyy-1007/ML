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
    df["publish_datetime"] = pd.to_datetime(df.get("publish_datetime"), errors="coerce", utc=True)
    df["text_key"] = df["title"].map(normalize_text)
    df["url_key"] = df.get("url", pd.Series(index=df.index, dtype="object")).map(normalize_text)

    unknown_label_rows = int(df["label"].isna().sum())
    missing_title_rows = int(df["title"].eq("").sum())
    duplicate_id_rows = int(df["record_id"].duplicated(keep="first").sum())
    duplicate_url_rows = int((df["url_key"].ne("") & df["url_key"].duplicated(keep="first")).sum())
    duplicate_text_rows = int((df["text_key"].ne("") & df["text_key"].duplicated(keep="first")).sum())
    report["unknown_label_rows"] = unknown_label_rows
    report["missing_title_rows"] = missing_title_rows
    report["duplicate_rows"] = {
        "record_id": duplicate_id_rows,
        "url": duplicate_url_rows,
        "title": duplicate_text_rows,
    }

    invalid = df["label"].isna() | df["record_id"].eq("") | df["title"].eq("")
    duplicate = df["record_id"].duplicated(keep="first")
    if "url_key" in df:
        duplicate = duplicate | (df["url_key"].ne("") & df["url_key"].duplicated(keep="first"))
    duplicate = duplicate | (df["text_key"].ne("") & df["text_key"].duplicated(keep="first"))
    report["rows_removed_before_split"] = int((invalid | duplicate).sum())
    report["rows_after_cleaning"] = int((~(invalid | duplicate)).sum())

    clean = df.loc[~(invalid | duplicate)].copy()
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
