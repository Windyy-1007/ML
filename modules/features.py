"""
TRADITIONAL FEATURE EXTRACTION

Purpose:
    Convert preprocessed Vietnamese news headlines into numerical
    feature vectors for Machine Learning-based Clickbait Detection.

Main Tasks:
    1. Load the fixed Train / Validation / Test datasets.
    2. Apply one of the 7 predefined preprocessing configurations.
    3. Extract traditional text features using 4 methods:
       - Bag of Words (BoW)
       - TF-IDF Unigram
       - TF-IDF Word N-gram
       - TF-IDF Character N-gram
    4. Fit the vectorizer on Train only and transform Validation
       and Test using the same vocabulary to prevent data leakage.
    5. Save feature matrices (.h5), fitted vectorizers (.joblib),
       and configuration metadata (.json).

Experimental Objective:
    Compare different combinations of Preprocessing × Feature
    Extraction × ML Model to identify the best-performing approach.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import joblib
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from modules.config import ROOT
from modules.preprocess import get_config, load_split_frames, preprocess_splits


#Each feature set is configurable: ngram_range, min_df, max_df, max_features.
FEATURE_SETS = {
    "bow":              {"type": "count", "analyzer": "word",    "ngram_range": (1, 1), "min_df": 1, "max_df": 1.0, "max_features": None},
    "tfidf_unigram":    {"type": "tfidf", "analyzer": "word",    "ngram_range": (1, 1), "min_df": 1, "max_df": 1.0, "max_features": None},
    "tfidf_word_ngram": {"type": "tfidf", "analyzer": "word",    "ngram_range": (1, 2), "min_df": 2, "max_df": 0.95, "max_features": None},
    "tfidf_char_ngram": {"type": "tfidf", "analyzer": "char_wb", "ngram_range": (2, 5), "min_df": 2, "max_df": 0.95, "max_features": 50000},
}


def build_vectorizer(settings: dict):
    params = {key: value for key, value in settings.items() if key != "type"}
    params["ngram_range"] = tuple(params["ngram_range"])
    if params["analyzer"] == "word":
        params["token_pattern"] = r"(?u)\b\w+\b"  

    if settings["type"] == "count":
        return CountVectorizer(lowercase=False, **params)
    return TfidfVectorizer(lowercase=False, sublinear_tf=True, **params)


def save_h5(path: Path, matrices: dict, labels: dict, ids: dict) -> None:
    with h5py.File(path, "w") as f:
        for split, X in matrices.items():
            g = f.create_group(split)
            g.create_dataset("data", data=X.data, compression="gzip")
            g.create_dataset("indices", data=X.indices, compression="gzip")
            g.create_dataset("indptr", data=X.indptr, compression="gzip")
            g.attrs["shape"] = X.shape
            g.create_dataset("labels", data=labels[split])
            g.create_dataset("ids", data=ids[split].astype(object), dtype=h5py.string_dtype())


def load_h5(path: str | Path) -> dict:
    out = {}
    with h5py.File(path, "r") as f:
        for split, g in f.items():
            X = sparse.csr_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=tuple(g.attrs["shape"]))
            out[split] = (X, g["labels"][:])
    return out


def build_and_save(preset: str = "lower", names: list[str] | None = None, overrides: dict | None = None,
                   processed_dir=None, out_dir=None) -> None:
    out_dir = Path(out_dir) if out_dir else ROOT / "features" / "traditional" / preset
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Read the fixed split and preprocess every title once.
    frames = load_split_frames(processed_dir)
    texts = preprocess_splits(frames, preset)
    labels = {split: df["label"].to_numpy() for split, df in frames.items()}
    ids = {split: df["record_id"].astype(str).to_numpy() for split, df in frames.items()}

    for name in names or FEATURE_SETS:
        settings = {**FEATURE_SETS[name], **(overrides or {})}

        # 2. Fit on train only, transform val/test with the same vocabulary.
        vectorizer = build_vectorizer(settings)
        matrices = {"train": vectorizer.fit_transform(texts["train"])}
        matrices["val"] = vectorizer.transform(texts["val"])
        matrices["test"] = vectorizer.transform(texts["test"])

        # 3. Save matrices, vectorizer and config.
        save_h5(out_dir / f"{name}.h5", matrices, labels, ids)
        joblib.dump(vectorizer, out_dir / f"{name}_vectorizer.joblib")
        config = {
            "feature_set": name,
            "settings": {k: list(v) if isinstance(v, tuple) else v for k, v in settings.items()},
            "preprocess_preset": preset,
            "preprocess": get_config(preset).to_dict(),
            "vocabulary_size": len(vectorizer.vocabulary_),
            "shapes": {split: list(X.shape) for split, X in matrices.items()},
        }
        (out_dir / f"{name}_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{preset:<10} {name:<17} vocab={config['vocabulary_size']:>6}  train={config['shapes']['train']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="lower", help="preprocessing preset from modules/preprocess.py")
    parser.add_argument("--features", nargs="+", choices=list(FEATURE_SETS), help="default: all 4")
    parser.add_argument("--ngram-range", nargs=2, type=int, metavar=("MIN", "MAX"), help="e.g. 1 3")
    parser.add_argument("--min-df", type=int, help="ignore terms in fewer than N training titles")
    parser.add_argument("--max-df", type=float, help="ignore terms in more than this share of titles, e.g. 0.9")
    parser.add_argument("--max-features", type=int, help="keep only the N most frequent terms")
    args = parser.parse_args()

    overrides = {"ngram_range": args.ngram_range, "min_df": args.min_df,
                 "max_df": args.max_df, "max_features": args.max_features}
    overrides = {key: value for key, value in overrides.items() if value is not None}  # only what was given
    build_and_save(args.preset, args.features, overrides)
