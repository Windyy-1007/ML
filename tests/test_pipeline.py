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


def test_strip_source_suffix_only_removes_publishers():
    from modules.preprocess import strip_source_suffix
    assert strip_source_suffix("G-Dragon cảm ơn Hà Nội - Báo Tiền Phong") == "G-Dragon cảm ơn Hà Nội"
    # two-level suffix
    assert strip_source_suffix("Canada bình thường lại với Ấn Độ - Chuyên trang An Ninh Thế Giới - Báo Công an Nhân dân") \
        == "Canada bình thường lại với Ấn Độ"
    # content after " - " must stay
    assert strip_source_suffix("Điểm thi lớp 10 năm học 2025 - 2026") == "Điểm thi lớp 10 năm học 2025 - 2026"
    assert strip_source_suffix("Man City 5-2 Al Ain: Đại tiệc 6 bàn") == "Man City 5-2 Al Ain: Đại tiệc 6 bàn"


def test_preset_keeps_suffix_only_when_asked():
    from modules.preprocess import PRESETS, preprocess_text
    title = "Sốc với album mới của aespa - Tạp chí SaoStar"
    assert preprocess_text(title, PRESETS["lower"]) == "sốc với album mới của aespa"
    assert preprocess_text(title, PRESETS["lower_keep_suffix"]).endswith("tạp chí saostar")


def test_mixed_publish_datetime_formats():
    from modules.data import parse_publish_datetime
    parsed = parse_publish_datetime(pd.Series(["2025-06-23T07:12:00.000Z", "2025-06-23T10:00:46+07:00",
                                               "Chủ Nhật, 22/06/2025 - 12:23", None]))
    assert parsed.notna().sum() == 3
    assert str(parsed[2]) == "2025-06-22 05:23:00+00:00"  # 12:23 Vietnam time = 05:23 UTC


def test_reposts_are_deduplicated_and_label_conflicts_dropped(tmp_path):
    rows = pd.DataFrame({
        "id": ["a1", "a2", "a3", "a4", "a5"],
        "title": ["Tiêu đề gốc", "Tiêu đề gốc - Báo VietnamNet", "Tin khác", "Tin khác - Báo Tiền Phong", "Tin riêng"],
        "source": ["VietNamNet", "Báo Mới", "24h", "Báo Mới", "VnExpress"],
        "label": ["clickbait", "clickbait", "clickbait", "non-clickbait", "non-clickbait"],
    })
    path = tmp_path / "toy.csv"
    rows.to_csv(path, index=False)
    clean, report = read_and_audit(path)
    assert list(clean["record_id"]) == ["a1", "a5"]  # original outlet kept, conflicting pair dropped
    assert report["label_conflict_groups"] == 1
