from pathlib import Path

import pandas as pd

from modules.data import normalize_columns, normalize_label, read_and_audit
from modules.metrics import classification_metrics
from modules.split import create_stratified_splits


def test_label_normalization():
    assert normalize_label("clickbait") == 1
    assert normalize_label("non-clickbait") == 0
    assert normalize_label(1) == 1


def test_column_normalization():
    df = normalize_columns(pd.DataFrame(columns=["id", "headline", "target"]))
    assert list(df.columns) == ["record_id", "title", "label"]


def test_split_is_stratified_and_leakage_free():
    rows = pd.DataFrame({
        "dataset_index": range(40),
        "record_id": [f"a{i}" for i in range(40)],
        "title": [f"Tiêu đề {i}" for i in range(40)],
        "text_key": [f"tiêu đề {i}" for i in range(40)],
        "label": [i % 2 for i in range(40)],
    })
    split, audit = create_stratified_splits(rows, seed=42, test_size=0.2, validation_size=0.1)
    assert audit["leakage_free"]
    assert set(split["split"]) == {"train", "validation", "test"}
    assert len(split) == 40


def test_metrics_keys():
    metrics = classification_metrics([0, 1, 1, 0], [0, 1, 0, 0])
    assert set(metrics) == {"accuracy", "precision", "recall", "f1", "macro_f1"}
