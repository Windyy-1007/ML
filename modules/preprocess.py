"""
VIETNAMESE TEXT PREPROCESSING

Purpose:
Clean and normalize Vietnamese news headlines before feature
extraction and Machine Learning-based Clickbait Detection.

Main Tasks:
    1. Normalize Unicode (NFC) and remove invisible characters.
    2. Clean redundant whitespace and strip the publisher suffix that the
       aggregator Báo Mới appends to titles (" - Báo Tiền Phong", ...).
    3. Perform Vietnamese word segmentation using PyVi (optional).
    4. Convert text to lowercase (optional).
    5. Remove punctuation (optional).
    6. Remove stopwords while preserving potentially useful
       clickbait indicators such as question words (optional).
    7. Provide 8 preprocessing configurations for ablation studies
       (7 original presets + lower_keep_suffix to measure the suffix shortcut).
    8. Load and preprocess Train / Validation / Test datasets
       consistently using the same configuration.

Experimental Objective:
Compare different preprocessing strategies to determine
which approach best preserves discriminative information.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from modules.config import ROOT


# Function words only. Question / demonstrative words ("gì", "ai", "này", "nào", "không") are kept on purpose: 
# English studies link them to clickbait (Chakraborty et al., 2016; Blom & Hansen, 2015). 
# The lower_nopunct vs lower_nopunct_nostop ablation tests this for Vietnamese.
STOPWORDS = set("""
và của là các có được cho với trong đã những một để thì ra đến về như lại từ sẽ cũng còn vào bị
theo tại đang nhưng mà nên hay hoặc sau trên ở bởi qua cùng đều rằng việc cái chiếc
tuy_nhiên trong_khi bởi_vì vì_vậy do_đó ngoài_ra
""".split())

# PUBLISHER SUFFIX
# Báo Mới (an aggregator) re-posts articles and appends the original publisher, sometimes in two
# segments: "... - Chuyên trang An Ninh Thế Giới - Báo Công an Nhân dân". 716/731 Báo Mới titles carry it.
# Titles with a suffix are 20% clickbait vs 34.5% without, so a model could learn
# "contains 'Báo ...' => non-clickbait" instead of how the headline is written (a shortcut).
# Only segments that name a publisher are removed; content after " - " is kept
# ("Man City 3-1 Al Ain: ...", "năm học 2025 - 2026").
_TAIL = re.compile(r"\s+[-–—|]\s+([^-–—|]+?)\s*$")
_PUBLISHER_PREFIX = re.compile(r"(?:báo|tạp\s+chí|thời\s+báo|chuyên\s+trang|đài\s+phát\s+thanh|đài\s+truyền\s+hình)\b")
_PUBLISHER_EXACT = {"bnews", "viettimes", "theleader", "công an tp.hcm", "giác ngộ", "đại biểu nhân dân"}


def strip_source_suffix(text: str) -> str:
    """Remove trailing ' - <publisher>' segments, repeatedly (handles 2-level suffixes)."""
    while True:
        match = _TAIL.search(text)
        if not match:
            return text
        segment = match.group(1).strip().casefold()
        if not (_PUBLISHER_PREFIX.match(segment) or segment in _PUBLISHER_EXACT):
            return text
        text = text[:match.start()].rstrip()


def has_source_suffix(text) -> bool:
    text = "" if not isinstance(text, str) else text
    return strip_source_suffix(text) != text


#PREPROCESSING CONFIGURATION
@dataclass(frozen=True)
class PreprocessConfig:
    strip_source_suffix: bool = True
    lowercase: bool = True
    remove_punctuation: bool = False
    remove_stopwords: bool = False
    word_segmentation: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


# One configuration per row of the ablation table in the report. (1-6 to BoW, TF-IDF, 7 to phobert )
# Every preset strips the publisher suffix. "lower_keep_suffix" is the one exception, kept only to
# measure how much the suffix shortcut inflates the score (compare it with "lower").
PRESETS = {
    "lower_keep_suffix":        PreprocessConfig(strip_source_suffix=False),
    "raw":                      PreprocessConfig(lowercase=False),
    "lower":                    PreprocessConfig(),
    "lower_nopunct":            PreprocessConfig(remove_punctuation=True),
    "lower_nopunct_nostop":     PreprocessConfig(remove_punctuation=True, remove_stopwords=True),
    "segmented":                PreprocessConfig(word_segmentation=True),
    "segmented_nopunct_nostop": PreprocessConfig(word_segmentation=True, remove_punctuation=True, remove_stopwords=True),
    "phobert":                  PreprocessConfig(lowercase=False, word_segmentation=True),  # input for PhoBERT
}


def get_config(config: str | dict | PreprocessConfig = "lower") -> PreprocessConfig:
    if isinstance(config, PreprocessConfig):
        return config
    if isinstance(config, dict):
        return PreprocessConfig(**config)
    if config not in PRESETS:
        raise ValueError(f"Unknown preset '{config}'. Choose from {list(PRESETS)}")
    return PRESETS[config]

#TEXT PREPROCESSING
def preprocess_text(text, config: PreprocessConfig) -> str:
    if not isinstance(text, str):
        text = "" if pd.isna(text) else str(text)

    text = unicodedata.normalize("NFC", text)
    text = re.sub("[\u200b-\u200f\u2060\ufeff]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if config.strip_source_suffix:
        text = strip_source_suffix(text)

    if config.word_segmentation and text:
        from pyvi import ViTokenizer
        text = ViTokenizer.tokenize(text)
    if config.lowercase:
        text = text.lower()
    if config.remove_punctuation:
        text = re.sub(r"[^\w\s]", " ", text)  
    if config.remove_stopwords:
        text = " ".join(word for word in text.split() if word.lower() not in STOPWORDS)

    return re.sub(r"\s+", " ", text).strip()


def preprocess_texts(texts, config: str | dict | PreprocessConfig = "lower") -> list[str]:
    config = get_config(config)
    return [preprocess_text(text, config) for text in texts]


#DATA SPLIT HELPERS
def load_split_frames(processed_dir: str | Path | None = None) -> dict[str, pd.DataFrame]:
    base = Path(processed_dir) if processed_dir else ROOT / "data" / "processed"
    frames = {}
    for split in ("train", "val", "test"):
        path = base / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy {path}. Hãy chạy `python scripts/run_pipeline.py` trước.")
        frames[split] = pd.read_csv(path, encoding="utf-8-sig")
    return frames


def preprocess_splits(frames: dict[str, pd.DataFrame], config="lower", text_column: str = "title") -> dict[str, list[str]]:
    return {split: preprocess_texts(frame[text_column], config) for split, frame in frames.items()}


if __name__ == "__main__":
    train = load_split_frames()["train"]
    # Pick titles with punctuation and stopwords so that the presets actually differ.
    has_punct = train["title"].str.contains(r"[?!:,]", regex=True, na=False)
    has_suffix = train["title"].map(has_source_suffix)
    examples = pd.concat([train[has_punct & (train["label"] == 1)].head(2), train[~has_punct].head(1),
                          train[has_suffix].head(1)])
    titles = examples["title"].tolist() or train["title"].head(3).tolist()
    for name, config in PRESETS.items():
        print(f"\n[{name}] {config.to_dict()}")
        for title in titles:
            print(f"  {title}\n  -> {preprocess_text(title, config)}")

"""[raw] {'lowercase': False, 'remove_punctuation': False, 'remove_stopwords': False, 'word_segmentation': False}
  Nhiều bệnh viện phía Nam ngừng chụp PET/CT: Cái 'áo cơ chế' làm khổ người bệnh
  -> Nhiều bệnh viện phía Nam ngừng chụp PET/CT: Cái 'áo cơ chế' làm khổ người bệnh
  Ngô Thanh Vân và Huy Trần sắp đón con đầu lòng?
  -> Ngô Thanh Vân và Huy Trần sắp đón con đầu lòng?
  Sân bay Vinh đóng cửa 6 tháng để nâng cấp
  -> Sân bay Vinh đóng cửa 6 tháng để nâng cấp

[lower] {'lowercase': True, 'remove_punctuation': False, 'remove_stopwords': False, 'word_segmentation': False}
  Nhiều bệnh viện phía Nam ngừng chụp PET/CT: Cái 'áo cơ chế' làm khổ người bệnh
  -> nhiều bệnh viện phía nam ngừng chụp pet/ct: cái 'áo cơ chế' làm khổ người bệnh
  Ngô Thanh Vân và Huy Trần sắp đón con đầu lòng?
  -> ngô thanh vân và huy trần sắp đón con đầu lòng?
  Sân bay Vinh đóng cửa 6 tháng để nâng cấp
  -> sân bay vinh đóng cửa 6 tháng để nâng cấp

[lower_nopunct] {'lowercase': True, 'remove_punctuation': True, 'remove_stopwords': False, 'word_segmentation': False}
  Nhiều bệnh viện phía Nam ngừng chụp PET/CT: Cái 'áo cơ chế' làm khổ người bệnh
  -> nhiều bệnh viện phía nam ngừng chụp pet ct cái áo cơ chế làm khổ người bệnh
  Ngô Thanh Vân và Huy Trần sắp đón con đầu lòng?
  -> ngô thanh vân và huy trần sắp đón con đầu lòng
  Sân bay Vinh đóng cửa 6 tháng để nâng cấp
  -> sân bay vinh đóng cửa 6 tháng để nâng cấp

[lower_nopunct_nostop] {'lowercase': True, 'remove_punctuation': True, 'remove_stopwords': True, 'word_segmentation': False}
  Nhiều bệnh viện phía Nam ngừng chụp PET/CT: Cái 'áo cơ chế' làm khổ người bệnh
  -> nhiều bệnh viện phía nam ngừng chụp pet ct áo cơ chế làm khổ người bệnh
  Ngô Thanh Vân và Huy Trần sắp đón con đầu lòng?
  -> ngô thanh vân huy trần sắp đón con đầu lòng
  Sân bay Vinh đóng cửa 6 tháng để nâng cấp
  -> sân bay vinh đóng cửa 6 tháng nâng cấp

[segmented] {'lowercase': True, 'remove_punctuation': False, 'remove_stopwords': False, 'word_segmentation': True}
  Nhiều bệnh viện phía Nam ngừng chụp PET/CT: Cái 'áo cơ chế' làm khổ người bệnh
  -> nhiều bệnh_viện phía nam ngừng chụp pet / ct : cái ' áo cơ_chế ' làm khổ người_bệnh
  Ngô Thanh Vân và Huy Trần sắp đón con đầu lòng?
  -> ngô_thanh_vân và huy_trần sắp đón con đầu_lòng ?
  Sân bay Vinh đóng cửa 6 tháng để nâng cấp
  -> sân_bay vinh đóng_cửa 6 tháng để nâng_cấp

[segmented_nopunct_nostop] {'lowercase': True, 'remove_punctuation': True, 'remove_stopwords': True, 'word_segmentation': True}
  Nhiều bệnh viện phía Nam ngừng chụp PET/CT: Cái 'áo cơ chế' làm khổ người bệnh
  -> nhiều bệnh_viện phía nam ngừng chụp pet ct áo cơ_chế làm khổ người_bệnh
  Ngô Thanh Vân và Huy Trần sắp đón con đầu lòng?
  -> ngô_thanh_vân huy_trần sắp đón con đầu_lòng
  Sân bay Vinh đóng cửa 6 tháng để nâng cấp
  -> sân_bay vinh đóng_cửa 6 tháng nâng_cấp

[phobert] {'lowercase': False, 'remove_punctuation': False, 'remove_stopwords': False, 'word_segmentation': True}
  Nhiều bệnh viện phía Nam ngừng chụp PET/CT: Cái 'áo cơ chế' làm khổ người bệnh
  -> Nhiều bệnh_viện phía Nam ngừng chụp PET / CT : Cái ' áo cơ_chế ' làm khổ người_bệnh
  Ngô Thanh Vân và Huy Trần sắp đón con đầu lòng?
  -> Ngô_Thanh_Vân và Huy_Trần sắp đón con đầu_lòng ?
  Sân bay Vinh đóng cửa 6 tháng để nâng cấp
  -> Sân_bay Vinh đóng_cửa 6 tháng để nâng_cấp"""