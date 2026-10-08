"""Steps, in order:
    1. Unicode NFC normalization (+ remove invisible zero-width characters)
    2. Whitespace cleaning
    3. Word segmentation with pyvi   (optional)  "Việt Nam" -> "Việt_Nam"
    4. Lowercase                     (optional)
    5. Remove punctuation            (optional)
    6. Remove stopwords              (optional)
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


@dataclass(frozen=True)
class PreprocessConfig:
    lowercase: bool = True
    remove_punctuation: bool = False
    remove_stopwords: bool = False
    word_segmentation: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


# One configuration per row of the ablation table in the report.
PRESETS = {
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


def preprocess_text(text, config: PreprocessConfig) -> str:
    if not isinstance(text, str):
        text = "" if pd.isna(text) else str(text)

    text = unicodedata.normalize("NFC", text)
    text = re.sub("[\u200b-\u200f\u2060\ufeff]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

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


#Data helpers, shared with features.py and phobert_features.py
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
    examples = pd.concat([train[has_punct & (train["label"] == 1)].head(2), train[~has_punct].head(1)])
    titles = examples["title"].tolist() or train["title"].head(3).tolist()
    for name, config in PRESETS.items():
        print(f"\n[{name}] {config.to_dict()}")
        for title in titles:
            print(f"  {title}\n  -> {preprocess_text(title, config)}")