"""Reproducible stratified splitting and leakage checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split


def create_stratified_splits(
    df: pd.DataFrame,
    seed: int = 42,
    test_size: float = 0.2,
    validation_size: float = 0.1,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assign every clean row exactly once to train/validation/test."""
    if test_size <= 0 or validation_size <= 0 or test_size + validation_size >= 1:
        raise ValueError("test_size and validation_size must be positive and sum to less than 1")
    positions = pd.Series(df.index.to_numpy(), index=df.index)
    labels = df["label"].to_numpy()
    train_pos, temp_pos = train_test_split(
        positions.to_numpy(),
        test_size=test_size + validation_size,
        random_state=seed,
        stratify=labels,
    )
    temp_labels = df.loc[temp_pos, "label"].to_numpy()
    relative_test_size = test_size / (test_size + validation_size)
    val_pos, test_pos = train_test_split(
        temp_pos,
        test_size=relative_test_size,
        random_state=seed,
        stratify=temp_labels,
    )
    split_by_position = {int(position): "train" for position in train_pos}
    split_by_position.update({int(position): "validation" for position in val_pos})
    split_by_position.update({int(position): "test" for position in test_pos})
    result = df.copy()
    result["split"] = result.index.map(split_by_position)
    if result["split"].isna().any() or result["split"].duplicated().all():
        raise AssertionError("Each row must receive exactly one split")

    audit = audit_splits(result)
    audit.update({
        "seed": seed,
        "requested_test_size": test_size,
        "requested_validation_size": validation_size,
        "counts": result["split"].value_counts().sort_index().to_dict(),
    })
    return result, audit


def audit_splits(df_with_split: pd.DataFrame) -> dict[str, Any]:
    """Check split disjointness by stable ID and normalized text key."""
    if "split" not in df_with_split:
        raise ValueError("Expected a split column")
    id_overlap: dict[str, list[str]] = {}
    text_overlap: dict[str, list[str]] = {}
    split_names = ["train", "validation", "test"]
    for left_index, left in enumerate(split_names):
        for right in split_names[left_index + 1 :]:
            left_ids = set(df_with_split.loc[df_with_split["split"] == left, "record_id"].astype(str))
            right_ids = set(df_with_split.loc[df_with_split["split"] == right, "record_id"].astype(str))
            left_text = set(df_with_split.loc[df_with_split["split"] == left, "text_key"].astype(str))
            right_text = set(df_with_split.loc[df_with_split["split"] == right, "text_key"].astype(str))
            id_overlap[f"{left}__{right}"] = sorted(left_ids & right_ids)
            text_overlap[f"{left}__{right}"] = sorted(left_text & right_text)
    audit = {
        "id_overlap": id_overlap,
        "text_key_overlap": text_overlap,
        "leakage_free": not any(id_overlap.values()) and not any(text_overlap.values()),
    }
    if not audit["leakage_free"]:
        raise AssertionError(f"Data leakage detected: {audit}")
    return audit


def save_splits(df_with_split: pd.DataFrame, indices_path: str | Path, processed_dir: str | Path) -> None:
    indices_path = Path(indices_path)
    processed_dir = Path(processed_dir)
    indices_path.parent.mkdir(parents=True, exist_ok=True)
    index_columns = ["dataset_index", "record_id", "text_key", "label", "split"]
    df_with_split[index_columns].sort_values("dataset_index").to_csv(indices_path, index=False, encoding="utf-8-sig")
    for split_name, file_name in (("train", "train.csv"), ("validation", "val.csv"), ("test", "test.csv")):
        subset = df_with_split.loc[df_with_split["split"] == split_name].drop(columns=["split"])
        subset.to_csv(processed_dir / file_name, index=False, encoding="utf-8-sig")

