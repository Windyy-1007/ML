"""EDA statistics, figures and Vietnamese observations."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid", font_scale=0.9)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[\wÀ-ỹ]+", str(text).casefold(), flags=re.UNICODE)


def top_ngrams(texts: Iterable[str], n: int, top_k: int) -> list[dict[str, Any]]:
    counter: Counter[tuple[str, ...]] = Counter()
    for text in texts:
        tokens = tokenize(text)
        counter.update(tuple(tokens[index : index + n]) for index in range(len(tokens) - n + 1))
    return [{"ngram": " ".join(gram), "count": int(count)} for gram, count in counter.most_common(top_k)]


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _bar(data: pd.DataFrame, x: str, y: str, title: str, path: Path, rotate: int = 0, percent: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=data, x=x, y=y, ax=ax, color="#4472C4")
    ax.set_title(title)
    if percent:
        ax.set_ylabel("Clickbait ratio")
        ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=rotate)
    _save(fig, path)


def run_eda(df: pd.DataFrame, figures_dir: str | Path, summary_path: str | Path, observations_path: str | Path, top_k: int = 20, example_k: int = 5) -> dict[str, Any]:
    """Generate all requested descriptive statistics and figures."""
    figures_dir = Path(figures_dir)
    summary_path = Path(summary_path)
    observations_path = Path(observations_path)
    figures_dir.mkdir(parents=True, exist_ok=True)
    text = df["title"].fillna("").astype(str)
    df = df.copy()
    df["word_count"] = text.map(lambda value: len(tokenize(value)))
    df["char_count"] = text.map(len)
    df["publish_datetime"] = pd.to_datetime(df["publish_datetime"], errors="coerce", utc=True)

    class_counts = df["label_name"].value_counts().reindex(["non-clickbait", "clickbait"], fill_value=0)
    length_stats = {
        "word_count": {str(key): float(value) for key, value in df["word_count"].describe().to_dict().items()},
        "char_count": {str(key): float(value) for key, value in df["char_count"].describe().to_dict().items()},
    }
    word_counter = Counter(token for value in text for token in tokenize(value))
    word_frequency = [{"word": word, "count": int(count)} for word, count in word_counter.most_common(top_k)]
    unigram_frequency = top_ngrams(text, 1, top_k)
    bigram_frequency = top_ngrams(text, 2, top_k)
    source_counts = df["source"].replace("", "Unknown").value_counts()
    category_counts = df["category"].replace("", "Unknown").value_counts()
    source_ratio = df.assign(source=df["source"].replace("", "Unknown")).groupby("source")["label"].agg(["count", "mean"]).sort_values("mean", ascending=False)
    category_ratio = df.assign(category=df["category"].replace("", "Unknown")).groupby("category")["label"].agg(["count", "mean"]).sort_values("mean", ascending=False)
    month_counts = df.dropna(subset=["publish_datetime"]).assign(month=lambda data: data["publish_datetime"].dt.tz_localize(None).dt.to_period("M").astype(str)).groupby("month").size()
    examples = {
        "clickbait": df.loc[df["label"] == 1, ["record_id", "title", "source", "category"]].head(example_k).to_dict("records"),
        "non_clickbait": df.loc[df["label"] == 0, ["record_id", "title", "source", "category"]].head(example_k).to_dict("records"),
    }
    summary: dict[str, Any] = {
        "n_samples": int(len(df)),
        "class_distribution": {str(key): int(value) for key, value in class_counts.items()},
        "class_ratio_clickbait": float(df["label"].mean()),
        "text_length": length_stats,
        "word_frequency": word_frequency,
        "ngram_frequency": {"unigram": unigram_frequency, "bigram": bigram_frequency},
        "source_distribution": {str(key): int(value) for key, value in source_counts.items()},
        "category_distribution": {str(key): int(value) for key, value in category_counts.items()},
        "clickbait_ratio_by_source": {str(index): {"count": int(row["count"]), "ratio": float(row["mean"])} for index, row in source_ratio.iterrows()},
        "clickbait_ratio_by_category": {str(index): {"count": int(row["count"]), "ratio": float(row["mean"])} for index, row in category_ratio.iterrows()},
        "time_distribution_by_month": {str(key): int(value) for key, value in month_counts.items()},
        "missing_by_column": {column: int(value) for column, value in df.isna().sum().items()},
        "duplicate_rows": {"record_id": int(df["record_id"].duplicated().sum()), "title": int(df["text_key"].duplicated().sum())},
        "examples": examples,
    }

    _bar(pd.DataFrame({"label": class_counts.index, "count": class_counts.values}), "label", "count", "Class distribution", figures_dir / "01_class_distribution.png")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(data=df, x="word_count", hue="label_name", bins=25, element="step", stat="density", common_norm=False, ax=axes[0])
    sns.histplot(data=df, x="char_count", hue="label_name", bins=25, element="step", stat="density", common_norm=False, ax=axes[1])
    axes[0].set_title("Title length by words")
    axes[1].set_title("Title length by characters")
    _save(fig, figures_dir / "02_text_length.png")
    _bar(pd.DataFrame(word_frequency), "word", "count", "Top word frequency", figures_dir / "03_word_frequency.png", rotate=55)
    _bar(pd.DataFrame(bigram_frequency), "ngram", "count", "Top bigram frequency", figures_dir / "04_ngram_frequency.png", rotate=55)
    _bar(source_counts.rename_axis("source").rename("count").reset_index(), "source", "count", "Samples by source", figures_dir / "05_source_distribution.png", rotate=35)
    category_data = category_counts.head(top_k).rename_axis("category").rename("count").reset_index()
    _bar(category_data, "category", "count", "Top categories by sample count", figures_dir / "06_category_distribution.png", rotate=60)
    source_ratio_data = source_ratio.rename_axis("source").reset_index().rename(columns={"mean": "ratio"})
    _bar(source_ratio_data, "source", "ratio", "Clickbait ratio by source", figures_dir / "07_clickbait_ratio_by_source.png", rotate=35, percent=True)
    category_ratio_data = category_ratio.head(top_k).rename_axis("category").reset_index().rename(columns={"mean": "ratio"})
    _bar(category_ratio_data, "category", "ratio", "Clickbait ratio by category", figures_dir / "08_clickbait_ratio_by_category.png", rotate=60, percent=True)
    if len(month_counts):
        _bar(month_counts.rename_axis("month").rename("count").reset_index(), "month", "count", "Samples by publication month", figures_dir / "09_time_distribution.png", rotate=45)
    else:
        _bar(pd.DataFrame({"month": ["Unknown"], "count": [len(df)]}), "month", "count", "Samples by publication month", figures_dir / "09_time_distribution.png")

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, default=str)
    observations_path.parent.mkdir(parents=True, exist_ok=True)
    observations_path.write_text(_observations(summary), encoding="utf-8")
    return summary


def _observations(summary: dict[str, Any]) -> str:
    class_dist = summary["class_distribution"]
    total = summary["n_samples"]
    clickbait = class_dist.get("clickbait", 0)
    clickbait_ratio = summary["class_ratio_clickbait"]
    word_stats = summary["text_length"]["word_count"]
    char_stats = summary["text_length"]["char_count"]
    source = summary["clickbait_ratio_by_source"]
    category = summary["clickbait_ratio_by_category"]
    source_max = max(source.items(), key=lambda item: item[1]["ratio"]) if source else ("N/A", {"ratio": 0})
    category_max = max(category.items(), key=lambda item: item[1]["ratio"]) if category else ("N/A", {"ratio": 0})
    return f"""# Nhận xét EDA ViClickbait-2025

## 01 — Class distribution

- Dataset có **{total:,} mẫu**, trong đó clickbait **{clickbait:,} ({clickbait_ratio:.1%})**.
- Tỷ lệ lớp là cơ sở để giữ stratification trong mọi split và nên báo cáo Macro-F1 cùng các metric chính.

## 02 — Text length

- Tiêu đề có trung bình **{word_stats['mean']:.1f} từ** và **{char_stats['mean']:.1f} ký tự**; median lần lượt là **{word_stats['50%']:.1f}** và **{char_stats['50%']:.1f}**.
- Phân bố theo label cho biết liệu độ dài tiêu đề có thể là một tín hiệu bề mặt của clickbait hay không; đây chỉ là tương quan mô tả, không phải bằng chứng nhân quả.

## 03 — Word frequency

- Biểu đồ cho thấy các từ xuất hiện nhiều nhất trong headline sau khi chuẩn hóa khoảng trắng và viết thường.
- Tần suất cao có thể phản ánh chủ đề/source của dataset, vì vậy không nên diễn giải trực tiếp là từ khóa clickbait.

## 04 — N-gram frequency

- Bigram phổ biến giúp nhận diện cụm từ báo chí lặp lại và là đầu vào hữu ích cho TF-IDF/ngram baseline.
- Khi huấn luyện, vectorizer phải fit trên train בלבד để tránh leakage thống kê từ validation/test.

## 05 — Source distribution

- Số mẫu giữa các nguồn có thể không đồng đều; metric tổng thể vì vậy cần được đọc cùng breakdown theo source.

## 06 — Category distribution

- Category có phân bố lệch và một số nhóm có thể rất nhỏ; các nhóm nhỏ cần được xem xét khi diễn giải clickbait ratio.

## 07 — Clickbait ratio by source

- Nguồn có ratio clickbait cao nhất trong dữ liệu là **{source_max[0]} ({source_max[1]['ratio']:.1%})**.
- Đây là thống kê mô tả của sample hiện có, không kết luận chất lượng biên tập của nguồn.

## 08 — Clickbait ratio by category

- Category có ratio clickbait cao nhất là **{category_max[0]} ({category_max[1]['ratio']:.1%})**.
- Với category ít mẫu, ratio có phương sai lớn; nên kèm sample count khi báo cáo.

## 09 — Time distribution

- Phân bố theo tháng cho biết phạm vi thời gian thu thập và giúp phát hiện concentration theo một giai đoạn.
- Nếu đánh giá khả năng tổng quát hóa theo thời gian, cần cân nhắc time-based holdout riêng thay vì chỉ dùng random split.

## Ví dụ tiêu biểu

### Clickbait

""" + "\n".join(f"- `{row['record_id']}` — {row['title']}" for row in summary["examples"]["clickbait"]) + f"""

### Non-clickbait

""" + "\n".join(f"- `{row['record_id']}` — {row['title']}" for row in summary["examples"]["non_clickbait"]) + "\n"
