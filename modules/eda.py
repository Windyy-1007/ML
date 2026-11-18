"""EDA statistics, figures and Vietnamese observations.

Every text statistic is computed on the headline AFTER removing the publisher suffix that Báo Mới
appends (" - Báo Tiền Phong"), i.e. on the text the models actually see. The suffix itself is
analysed separately (figure 13) because it is a label shortcut, not headline wording.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from modules.data import parse_publish_datetime
from modules.preprocess import STOPWORDS, has_source_suffix, strip_source_suffix

sns.set_theme(style="whitegrid", font_scale=0.9)

LABEL_ORDER = ["non-clickbait", "clickbait"]
PALETTE = {"non-clickbait": "#4472C4", "clickbait": "#E07B39"}

# Surface cues compared between the two classes (figure 10). Matched on the headline with its
# original casing. Words that are often something else were left out on purpose:
# "sao" (= celebrity), "liệu" (= "dữ liệu"), uppercase "AI" (= artificial intelligence).
CUES = {
    "Dấu ?": r"\?",
    "Dấu !": r"!",
    "Ngoặc kép / ngoặc đơn": r"[\"'“”‘’]",
    "Dấu hai chấm": r":",
    "Dấu ba chấm": r"\.\.\.|…",
    "Có chữ số": r"\d",
    "Bắt đầu bằng số": r"^\d",
    "Từ để hỏi (gì, ai, nào, vì sao…)": r"(?<!\w)(?:(?i:gì|nào|vì sao|tại sao|bao nhiêu|thế nào|liệu có)|[Aa]i)(?!\w)",
    "Từ chỉ định (này, đây, đó)": r"(?<!\w)(?i:này|đây|đó)(?!\w)",
    "Từ gây tò mò (danh sách tự chọn)": r"(?<!\w)(?i:sốc|bất ngờ|choáng|ngỡ ngàng|gây bão|hé lộ|sự thật|bí mật|không ngờ|khó tin)(?!\w)",
}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[\wÀ-ỹ]+", str(text).casefold(), flags=re.UNICODE)


def top_ngrams(texts: Iterable[str], n: int, top_k: int) -> list[dict[str, Any]]:
    counter: Counter[tuple[str, ...]] = Counter()
    for text in texts:
        tokens = tokenize(text)
        counter.update(tuple(tokens[index : index + n]) for index in range(len(tokens) - n + 1))
    return [{"ngram": " ".join(gram), "count": int(count)} for gram, count in counter.most_common(top_k)]


def content_counter(texts: Iterable[str]) -> Counter[str]:
    """Word counts without stopwords and pure numbers."""
    return Counter(token for text in texts for token in tokenize(text) if token not in STOPWORDS and not token.isdigit())


def distinctive_words(target: Counter[str], other: Counter[str], top_k: int, min_count: int = 10, alpha: float = 1.0) -> list[dict[str, Any]]:
    """Smoothed log-odds ratio: > 0 means the word is relatively more frequent in `target`."""
    vocab = [word for word in set(target) | set(other) if target[word] + other[word] >= min_count]
    n_target, n_other, size = sum(target.values()), sum(other.values()), len(vocab)
    rows = []
    for word in vocab:
        p_target = (target[word] + alpha) / (n_target + alpha * size)
        p_other = (other[word] + alpha) / (n_other + alpha * size)
        rows.append({"word": word, "log_odds": round(math.log(p_target / p_other), 4),
                     "count_clickbait": int(target[word]), "count_non_clickbait": int(other[word])})
    rows.sort(key=lambda row: (-row["log_odds"], row["word"]))  # word as tie-breaker -> deterministic order
    return rows[:top_k] + rows[-top_k:][::-1]


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _bar(data: pd.DataFrame, x: str, y: str, title: str, path: Path, rotate: int = 0, percent: bool = False,
         n_labels: Iterable[int] | None = None, log_y: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=data, x=x, y=y, ax=ax, color="#4472C4")
    ax.set_title(title)
    if percent:
        ax.set_ylabel("Clickbait ratio")
        ax.set_ylim(0, 1)
    if log_y:
        ax.set_yscale("log")
        ax.set_ylabel(f"{y} (log scale)")
    if n_labels is not None:  # sample size above each bar: small groups have unreliable ratios
        for patch, n in zip(ax.patches, n_labels):
            ax.annotate(f"n={n}", (patch.get_x() + patch.get_width() / 2, patch.get_height()),
                        ha="center", va="bottom", fontsize=7, xytext=(0, 2), textcoords="offset points")
    ax.tick_params(axis="x", rotation=rotate)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right" if rotate else "center")
    _save(fig, path)


def run_eda(df: pd.DataFrame, figures_dir: str | Path, summary_path: str | Path, observations_path: str | Path,
            top_k: int = 20, example_k: int = 5, quality: dict[str, Any] | None = None) -> dict[str, Any]:
    """Generate all descriptive statistics and figures.

    `quality` (optional) is the report from `read_and_audit`; when given, the cleaning steps
    (duplicates, label conflicts) are summarised in the observations.
    """
    figures_dir = Path(figures_dir)
    summary_path = Path(summary_path)
    observations_path = Path(observations_path)
    figures_dir.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    raw_title = df["title"].fillna("").astype(str)
    text = raw_title.map(strip_source_suffix)  # what the models see
    df["has_source_suffix"] = raw_title.map(has_source_suffix)
    df["word_count"] = text.map(lambda value: len(tokenize(value)))
    df["char_count"] = text.map(len)
    df["publish_datetime"] = parse_publish_datetime(df["publish_datetime"])
    is_click = df["label"] == 1

    # ---- 01-09: overall statistics -------------------------------------------------------------
    class_counts = df["label_name"].value_counts().reindex(LABEL_ORDER, fill_value=0)
    length_stats = {
        "word_count": {str(key): float(value) for key, value in df["word_count"].describe().to_dict().items()},
        "char_count": {str(key): float(value) for key, value in df["char_count"].describe().to_dict().items()},
    }
    length_by_label = {
        column: {label: {str(k): float(v) for k, v in group.describe().to_dict().items()}
                 for label, group in df.groupby("label_name")[column]}
        for column in ("word_count", "char_count")
    }
    word_counter = Counter(token for value in text for token in tokenize(value))
    word_frequency = [{"word": word, "count": int(count)} for word, count in word_counter.most_common(top_k)]
    raw_top_word, raw_top_count = Counter(token for value in raw_title for token in tokenize(value)).most_common(1)[0]
    unigram_frequency = top_ngrams(text, 1, top_k)
    bigram_frequency = top_ngrams(text, 2, top_k)
    source_counts = df["source"].replace("", "Unknown").value_counts()
    category_counts = df["category"].replace("", "Unknown").value_counts()
    source_ratio = df.assign(source=df["source"].replace("", "Unknown")).groupby("source")["label"].agg(["count", "mean"]).sort_values("mean", ascending=False)
    category_ratio = df.assign(category=df["category"].replace("", "Unknown")).groupby("category")["label"].agg(["count", "mean"]).sort_values("mean", ascending=False)
    dated = df.dropna(subset=["publish_datetime"])
    month_counts = dated.assign(month=lambda data: data["publish_datetime"].dt.tz_localize(None).dt.to_period("M").astype(str)).groupby("month").size()

    # ---- 10-13: comparisons between the two labels ------------------------------------------
    cue_rows = []
    for name, pattern in CUES.items():
        has_cue = text.str.contains(pattern, regex=True)
        rate_click, rate_non = float(has_cue[is_click].mean()), float(has_cue[~is_click].mean())
        cue_rows.append({"cue": name, "clickbait": rate_click, "non-clickbait": rate_non,
                         "ratio": rate_click / rate_non if rate_non else None,
                         "clickbait_ratio_when_present": float(df.loc[has_cue, "label"].mean()) if has_cue.any() else None,
                         "n_present": int(has_cue.sum())})
    counter_click, counter_non = content_counter(text[is_click]), content_counter(text[~is_click])
    top_words_by_label = {
        "clickbait": [{"word": w, "count": int(c)} for w, c in counter_click.most_common(15)],
        "non-clickbait": [{"word": w, "count": int(c)} for w, c in counter_non.most_common(15)],
    }
    distinct = distinctive_words(counter_click, counter_non, top_k=15)
    suffix_by_source = df.groupby("source")["has_source_suffix"].agg(["count", "mean"]).sort_values("mean", ascending=False)
    suffix_ratio = df.groupby("has_source_suffix")["label"].agg(["count", "mean"])

    summary: dict[str, Any] = {
        "n_samples": int(len(df)),
        "text_note": "Text statistics use titles with the publisher suffix removed (modules.preprocess.strip_source_suffix).",
        "class_distribution": {str(key): int(value) for key, value in class_counts.items()},
        "class_ratio_clickbait": float(df["label"].mean()),
        "text_length": length_stats,
        "text_length_by_label": length_by_label,
        "word_frequency": word_frequency,
        "top_word_before_suffix_removal": {"word": raw_top_word, "count": int(raw_top_count),
                                           "count_after_removal": int(word_counter[raw_top_word])},
        "ngram_frequency": {"unigram": unigram_frequency, "bigram": bigram_frequency},
        "source_distribution": {str(key): int(value) for key, value in source_counts.items()},
        "category_distribution": {str(key): int(value) for key, value in category_counts.items()},
        "clickbait_ratio_by_source": {str(index): {"count": int(row["count"]), "ratio": float(row["mean"])} for index, row in source_ratio.iterrows()},
        "clickbait_ratio_by_category": {str(index): {"count": int(row["count"]), "ratio": float(row["mean"])} for index, row in category_ratio.iterrows()},
        "time_distribution_by_month": {str(key): int(value) for key, value in month_counts.items()},
        "date_range": {"min": str(dated["publish_datetime"].min()), "max": str(dated["publish_datetime"].max()),
                       "n_dated": int(len(dated)), "n_missing": int(df["publish_datetime"].isna().sum())},
        "cues_by_label": cue_rows,
        "top_content_words_by_label": top_words_by_label,
        "distinctive_words_log_odds": distinct,
        "source_suffix": {
            "n_titles_with_suffix": int(df["has_source_suffix"].sum()),
            "share_by_source": {str(index): {"count": int(row["count"]), "share": float(row["mean"])} for index, row in suffix_by_source.iterrows()},
            "clickbait_ratio": {("with_suffix" if index else "without_suffix"): {"count": int(row["count"]), "ratio": float(row["mean"])} for index, row in suffix_ratio.iterrows()},
        },
        "missing_by_column": {column: int(value) for column, value in df.isna().sum().items()},
        "duplicate_rows": {"record_id": int(df["record_id"].duplicated().sum()), "title": int(df["text_key"].duplicated().sum())},
        "examples": {
            "clickbait": df.loc[is_click, ["record_id", "title", "source", "category"]].head(example_k).to_dict("records"),
            "non_clickbait": df.loc[~is_click, ["record_id", "title", "source", "category"]].head(example_k).to_dict("records"),
        },
    }

    # ---- figures -------------------------------------------------------------------------------
    _bar(pd.DataFrame({"label": class_counts.index, "count": class_counts.values}), "label", "count", "Class distribution",
         figures_dir / "01_class_distribution.png", n_labels=class_counts.values)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, column, name in ((axes[0], "word_count", "words"), (axes[1], "char_count", "characters")):
        sns.histplot(data=df, x=column, hue="label_name", hue_order=LABEL_ORDER, palette=PALETTE, bins=25,
                     element="step", stat="density", common_norm=False, ax=ax)
        for label in LABEL_ORDER:
            ax.axvline(df.loc[df["label_name"] == label, column].median(), color=PALETTE[label], linestyle="--", linewidth=1)
        ax.set_title(f"Title length by {name} (dashed = median per class)")
    _save(fig, figures_dir / "02_text_length.png")
    _bar(pd.DataFrame(word_frequency), "word", "count", "Top word frequency (publisher suffix removed)", figures_dir / "03_word_frequency.png", rotate=55)
    _bar(pd.DataFrame(bigram_frequency), "ngram", "count", "Top bigram frequency (publisher suffix removed)", figures_dir / "04_ngram_frequency.png", rotate=55)
    _bar(source_counts.rename_axis("source").rename("count").reset_index(), "source", "count", "Samples by source", figures_dir / "05_source_distribution.png", rotate=35)
    category_data = category_counts.head(top_k).rename_axis("category").rename("count").reset_index()
    _bar(category_data, "category", "count", "Top categories by sample count", figures_dir / "06_category_distribution.png", rotate=60)
    source_ratio_data = source_ratio.rename_axis("source").reset_index().rename(columns={"mean": "ratio"})
    _bar(source_ratio_data, "source", "ratio", "Clickbait ratio by source", figures_dir / "07_clickbait_ratio_by_source.png",
         rotate=35, percent=True, n_labels=source_ratio_data["count"])
    category_ratio_data = category_ratio.head(top_k).rename_axis("category").reset_index().rename(columns={"mean": "ratio"})
    _bar(category_ratio_data, "category", "ratio", "Clickbait ratio by category", figures_dir / "08_clickbait_ratio_by_category.png",
         rotate=60, percent=True, n_labels=category_ratio_data["count"])
    if len(month_counts):
        _bar(month_counts.rename_axis("month").rename("count").reset_index(), "month", "count",
             "Samples by publication month (log scale)", figures_dir / "09_time_distribution.png", rotate=45, log_y=True)
    else:
        _bar(pd.DataFrame({"month": ["Unknown"], "count": [len(df)]}), "month", "count", "Samples by publication month", figures_dir / "09_time_distribution.png")

    cue_long = pd.DataFrame(cue_rows).melt(id_vars="cue", value_vars=LABEL_ORDER, var_name="label", value_name="share")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(data=cue_long, y="cue", x="share", hue="label", hue_order=LABEL_ORDER, palette=PALETTE, ax=ax)
    ax.set_xlabel("Share of titles containing the cue")
    ax.set_ylabel("")
    ax.set_title("Surface cues by label")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    _save(fig, figures_dir / "10_cues_by_label.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, label in zip(axes, LABEL_ORDER):
        data = pd.DataFrame(top_words_by_label[label])
        sns.barplot(data=data, y="word", x="count", color=PALETTE[label], ax=ax)
        ax.set_title(f"Top content words: {label} (stopwords removed)")
        ax.set_ylabel("")
    _save(fig, figures_dir / "11_top_words_by_label.png")

    distinct_df = pd.DataFrame(distinct)
    distinct_df["leans"] = distinct_df["log_odds"].map(lambda value: "clickbait" if value > 0 else "non-clickbait")
    fig, ax = plt.subplots(figsize=(9, 8))
    sns.barplot(data=distinct_df, y="word", x="log_odds", hue="leans", hue_order=LABEL_ORDER, palette=PALETTE, dodge=False, ax=ax)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Most distinctive words (smoothed log-odds, words with >= 10 occurrences)")
    ax.set_xlabel("log-odds ratio (> 0: more typical of clickbait)")
    ax.set_ylabel("")
    _save(fig, figures_dir / "12_distinctive_words.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    share = suffix_by_source.rename_axis("source").reset_index()
    sns.barplot(data=share, x="source", y="mean", color="#7F7F7F", ax=axes[0])
    axes[0].set_title("Share of titles ending with ' - <publisher>'")
    axes[0].set_ylabel("Share")
    axes[0].set_ylim(0, 1)
    axes[0].tick_params(axis="x", rotation=35)
    ratio = suffix_ratio.rename(index={True: "with suffix", False: "without suffix"}).rename_axis("group").reset_index()
    sns.barplot(data=ratio, x="group", y="mean", color="#E07B39", ax=axes[1])
    for patch, n in zip(axes[1].patches, ratio["count"]):
        axes[1].annotate(f"n={n}", (patch.get_x() + patch.get_width() / 2, patch.get_height()), ha="center", va="bottom", fontsize=8)
    axes[1].axhline(df["label"].mean(), color="black", linestyle="--", linewidth=0.8)
    axes[1].set_title("Clickbait ratio by publisher suffix (dashed = overall)")
    axes[1].set_ylabel("Clickbait ratio")
    axes[1].set_ylim(0, 1)
    _save(fig, figures_dir / "13_source_suffix.png")

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, default=str)
    observations_path.parent.mkdir(parents=True, exist_ok=True)
    observations_path.write_text(_observations(summary, quality), encoding="utf-8")
    return summary


def _pct(value: float) -> str:
    return f"{value:.1%}"


def _observations(summary: dict[str, Any], quality: dict[str, Any] | None = None) -> str:
    total = summary["n_samples"]
    class_dist = summary["class_distribution"]
    ratio = summary["class_ratio_clickbait"]
    words, chars = summary["text_length"]["word_count"], summary["text_length"]["char_count"]
    by_label_w = summary["text_length_by_label"]["word_count"]
    by_label_c = summary["text_length_by_label"]["char_count"]
    gap = by_label_w["clickbait"]["mean"] - by_label_w["non-clickbait"]["mean"]
    length_verdict = ("gần như không khác nhau, nên **độ dài không phải tín hiệu phân biệt đáng kể**"
                      if abs(gap) < 1 else f"clickbait {'dài' if gap > 0 else 'ngắn'} hơn khoảng {abs(gap):.1f} từ")
    source = summary["clickbait_ratio_by_source"]
    category = summary["clickbait_ratio_by_category"]
    src_items = list(source.items())
    cat_items = list(category.items())
    small_cats = [f"{name} (n={info['count']})" for name, info in cat_items if info["count"] < 100]
    months = summary["time_distribution_by_month"]
    top_month, top_month_n = max(months.items(), key=lambda item: item[1]) if months else ("N/A", 0)
    dated = summary["date_range"]["n_dated"]
    cues = sorted((row for row in summary["cues_by_label"] if row["ratio"]), key=lambda row: row["ratio"], reverse=True)
    strong = [row for row in cues if row["ratio"] >= 2 and row["n_present"] >= 30]
    weak = [row for row in cues if 0.8 <= row["ratio"] <= 1.25]
    inverse = [row for row in cues if row["ratio"] < 0.8 and row["n_present"] >= 30]
    distinct = summary["distinctive_words_log_odds"]
    half = len(distinct) // 2
    click_words = ", ".join(f"*{row['word']}*" for row in distinct[:8])
    non_words = ", ".join(f"*{row['word']}*" for row in distinct[half:half + 8])
    suffix = summary["source_suffix"]
    with_s, without_s = suffix["clickbait_ratio"].get("with_suffix"), suffix["clickbait_ratio"].get("without_suffix")
    top_suffix_source = next(iter(suffix["share_by_source"].items()))

    def cue_line(row: dict[str, Any]) -> str:
        return f"{row['cue']}: {_pct(row['clickbait'])} tiêu đề clickbait so với {_pct(row['non-clickbait'])} tiêu đề thường (gấp {row['ratio']:.1f} lần)"

    cleaning = ""
    if quality:
        dup = quality.get("duplicate_rows", {})
        cleaning = f"""
## 00 — Làm sạch dữ liệu

- File gốc có **{quality['raw_rows']:,} dòng**; sau làm sạch còn **{quality['rows_after_cleaning']:,} dòng** (bỏ {quality['rows_removed_before_split']} dòng).
- Trùng tiêu đề y hệt: {dup.get('title_exact', 0)} dòng. Trùng sau khi bỏ đuôi tên báo: **{dup.get('title_ignoring_source_suffix', 0)} dòng**, chủ yếu là bài Báo Mới đăng lại từ VietNamNet, SaoStar, 24h… Nếu không gộp, hai bản của cùng một bài có thể rơi vào train và test (rò rỉ dữ liệu).
- **{quality.get('label_conflict_groups', 0)} cặp trùng có nhãn mâu thuẫn** (cùng tiêu đề, một bản clickbait, một bản không) → bỏ cả {quality.get('label_conflict_rows_removed', 0)} dòng vì không có nhãn đáng tin. Đây cũng là dấu hiệu nhãn của dataset có nhiễu, nên trần hiệu năng của mọi mô hình bị giới hạn.
- Cột ngày trộn nhiều định dạng; sau khi parse đúng chỉ còn {quality.get('publish_datetime_unparsed', 0)} giá trị không đọc được (các dòng trống vốn đã trống trong file gốc).
"""

    return f"""# Nhận xét EDA ViClickbait-2025

> Mọi thống kê về văn bản tính trên tiêu đề **đã bỏ đuôi tên báo** (" - Báo X"), tức đúng phần văn bản mô hình nhìn thấy. Đuôi được phân tích riêng ở mục 13.
{cleaning}
## 01 — Class distribution

- Dataset có **{total:,} mẫu**: clickbait **{class_dist.get('clickbait', 0):,} ({_pct(ratio)})**, non-clickbait **{class_dist.get('non-clickbait', 0):,}**.
- Lớp lệch khoảng 1:2,2 → giữ stratification khi chia tập; metric chính là **Macro-F1** (accuracy của mô hình luôn đoán "non-clickbait" đã là {_pct(1 - ratio)}).

## 02 — Text length

- Trung bình **{words['mean']:.1f} từ / {chars['mean']:.1f} ký tự** (median {words['50%']:.0f} từ / {chars['50%']:.0f} ký tự).
- Theo nhãn: clickbait {by_label_w['clickbait']['mean']:.1f} từ, non-clickbait {by_label_w['non-clickbait']['mean']:.1f} từ ({by_label_c['clickbait']['mean']:.1f} và {by_label_c['non-clickbait']['mean']:.1f} ký tự) → {length_verdict}.

## 03 — Word frequency

- Từ phổ biến nhất: {", ".join(f"*{row['word']}*" for row in summary['word_frequency'][:8])}. Đây là âm tiết (chưa tách từ), gồm hư từ và âm tiết của các cụm phổ biến như *Việt Nam*, *công an*; tần suất chung không cho biết từ nào đặc trưng cho clickbait, xem mục 11–12.
- Nếu không bỏ đuôi tên báo, từ đứng đầu là *{summary['top_word_before_suffix_removal']['word']}* ({summary['top_word_before_suffix_removal']['count']} lần, sau khi bỏ đuôi còn {summary['top_word_before_suffix_removal']['count_after_removal']}). Phần chênh lệch đến từ đuôi " - Báo X", là artefact của nguồn tổng hợp chứ không phải đặc điểm của tiêu đề.

## 04 — N-gram frequency

- Bigram phổ biến: {", ".join(f"*{row['ngram']}*" for row in summary['ngram_frequency']['bigram'][:6])} — chủ yếu là địa danh và cụm từ báo chí, gợi ý chủ đề hơn là phong cách viết.
- Vectorizer (BoW/TF-IDF) chỉ được fit trên train để tránh rò rỉ thống kê từ validation/test.

## 05 — Source distribution

- {len(source)} nguồn, lớn nhất là {next(iter(summary['source_distribution']))} ({next(iter(summary['source_distribution'].values()))} mẫu), nhỏ nhất là {list(summary['source_distribution'])[-1]} ({list(summary['source_distribution'].values())[-1]} mẫu) → cần đọc metric tổng cùng breakdown theo nguồn.

## 06 — Category distribution

- {len(category)} chuyên mục; "Other" chiếm {_pct(summary['category_distribution'].get('Other', 0) / total)} nên category là thông tin thô, không đủ tinh để phân tích sâu.

## 07 — Clickbait ratio by source

- Cao nhất: {", ".join(f"**{name}** {_pct(info['ratio'])} (n={info['count']})" for name, info in src_items[:2])}; thấp nhất: {", ".join(f"**{name}** {_pct(info['ratio'])} (n={info['count']})" for name, info in src_items[-2:])}.
- Nhãn phụ thuộc mạnh vào nguồn, nên mô hình có thể học "văn phong của báo" thay vì "clickbait". Khi đánh giá cần báo cáo kết quả theo từng nguồn. Đây là thống kê của mẫu, không phải nhận định về chất lượng biên tập của báo.

## 08 — Clickbait ratio by category

- Cao nhất: {", ".join(f"**{name}** {_pct(info['ratio'])} (n={info['count']})" for name, info in cat_items[:2])}; thấp nhất: **{cat_items[-1][0]}** {_pct(cat_items[-1][1]['ratio'])} (n={cat_items[-1][1]['count']}).
- Nhóm dưới 100 mẫu ({", ".join(small_cats) if small_cats else "không có"}) có tỷ lệ dao động lớn; nên kèm n khi báo cáo (đã ghi trên hình).

## 09 — Time distribution

- {dated:,} mẫu có ngày hợp lệ, từ {summary['date_range']['min'][:10]} đến {summary['date_range']['max'][:10]}; riêng **{top_month} chiếm {top_month_n:,} mẫu ({_pct(top_month_n / dated)})** (trục y dùng thang log).
- Dữ liệu tập trung trong vài tuần nên random split không kiểm tra được khả năng tổng quát hóa theo thời gian; nêu đây là giới hạn trong báo cáo.

## 10 — Surface cues by label

- Tín hiệu mạnh (gấp ≥ 2 lần, ≥ 30 tiêu đề):
{chr(10).join(f"  - {cue_line(row)}" for row in strong) or "  - (không có)"}
- Tín hiệu ngược (phổ biến hơn ở tiêu đề thường): {"; ".join(f"{row['cue']}: {_pct(row['clickbait'])} tiêu đề clickbait so với {_pct(row['non-clickbait'])} tiêu đề thường" for row in inverse) or "không có"}. Tiêu đề tin thường hay nêu số liệu cụ thể (ngày, số tiền, số người), nên chữ số không phải dấu hiệu clickbait; riêng số đứng đầu câu (kiểu "5 cách…") thì nghiêng về clickbait.
- Gần như không phân biệt: {", ".join(row['cue'] for row in weak) or "không có"}.
- Hệ quả: **dấu câu mang tín hiệu**, nên dự đoán các preset bỏ dấu câu (`lower_nopunct…`) sẽ kém hơn; đây là giả thuyết để bảng ablation kiểm chứng. Lưu ý: danh sách "từ gây tò mò" do nhóm tự chọn, chỉ mang tính minh họa.

## 11 — Top content words by label

- Clickbait: {", ".join(f"*{row['word']}*" for row in summary['top_content_words_by_label']['clickbait'][:8])}.
- Non-clickbait: {", ".join(f"*{row['word']}*" for row in summary['top_content_words_by_label']['non-clickbait'][:8])}.
- Hai danh sách trùng nhiều vì tần suất thô bị chi phối bởi chủ đề chung; mục 12 cho thấy rõ khác biệt hơn.

## 12 — Distinctive words (log-odds)

- Nghiêng về clickbait: {click_words}.
- Nghiêng về non-clickbait: {non_words}.
- "Từ" ở đây là âm tiết (chưa tách từ), ví dụ *ngờ* đến từ *bất ngờ*, *cãi* từ *tranh cãi*. Nhóm clickbait nghiêng về cảm xúc và gây tò mò (*sốc*, *bất ngờ*, *tranh cãi*, *gây chú ý*, *âm thầm*, *thói quen*) và từ chỉ định (*này*); nhóm thường nghiêng về hành chính, thông tin thủ tục (*UBND*, *phường*, *quy hoạch*, *dự án*, *vận hành*, *bảng xếp hạng*).
- Đây là thống kê mô tả trên toàn bộ dữ liệu, không dùng để chọn đặc trưng cho mô hình (tránh rò rỉ từ tập test).

## 13 — Publisher suffix (" - Báo X")

- **{suffix['n_titles_with_suffix']:,} tiêu đề** có đuôi tên báo; gần như toàn bộ thuộc **{top_suffix_source[0]} ({_pct(top_suffix_source[1]['share'])} tiêu đề của nguồn này)**.
- Tỷ lệ clickbait: có đuôi **{_pct(with_s['ratio']) if with_s else 'N/A'}** so với không đuôi **{_pct(without_s['ratio']) if without_s else 'N/A'}**.
- Nếu giữ đuôi, mô hình có thể học đường tắt "có chữ *Báo …* → không phải clickbait". Vì vậy mọi preset đều bỏ đuôi; preset `lower_keep_suffix` được giữ lại chỉ để đo mức ảnh hưởng của đường tắt này.

## Ví dụ tiêu biểu

### Clickbait

""" + "\n".join(f"- `{row['record_id']}` — {row['title']}" for row in summary["examples"]["clickbait"]) + """

### Non-clickbait

""" + "\n".join(f"- `{row['record_id']}` — {row['title']}" for row in summary["examples"]["non_clickbait"]) + "\n"
