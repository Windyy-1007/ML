"""
TRADITIONAL MACHINE LEARNING TRAINING & EVALUATION

Purpose:
    Train, optimize, and evaluate traditional Machine Learning
    classifiers for Vietnamese Clickbait Detection.

Main Tasks:
    1. Load precomputed BoW and TF-IDF feature matrices.
    2. Train four classifiers:
       - Majority Baseline
       - Multinomial Naive Bayes
       - Logistic Regression
       - Linear SVM
    3. Optimize hyperparameters using Grid Search or Random Search.
    4. Select the best configuration for each model based on
       Validation Macro F1-score.
    5. Evaluate selected models on the Test dataset.
    6. Analyze performance by data source and confusion matrix.
    7. Save experiment results, metrics, configurations,
       and the overall best trained model.

Experimental Objective:
    Find the best combination of Preprocessing × Feature Extraction × ML Model × Hyperparameters.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, ParameterGrid, PredefinedSplit, RandomizedSearchCV

from modules.classifiers import MODEL_NAMES, PARAM_GRIDS, SEED, build_model
from modules.config import ROOT
from modules.features import FEATURE_SETS, load_h5
from modules.metrics import classification_metrics
from modules.preprocess import load_split_frames

SCORING = {"macro_f1": "f1_macro", "accuracy": "accuracy", "f1": "f1"}


def load_features(preset: str, feature: str) -> dict:
    path = ROOT / "features" / "traditional" / preset / f"{feature}.h5"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m modules.features --preset {preset}")
    return load_h5(path) 


def tune(model_name: str, data: dict, search: str = "grid", n_iter: int = 20) -> list[dict]:
    """Try every hyperparameter setting: fit on train, score on validation."""
    (X_train, y_train), (X_val, y_val) = data["train"], data["val"]
    X = sparse.vstack([X_train, X_val]).tocsr()
    y = np.concatenate([y_train, y_val])
    fold = np.r_[np.full(len(y_train), -1), np.zeros(len(y_val))]  # -1 = always train, 0 = validation

    grid = PARAM_GRIDS[model_name]
    options = dict(scoring=SCORING, refit=False, cv=PredefinedSplit(fold), n_jobs=-1)
    if search == "random" and len(ParameterGrid(grid)) > n_iter:
        searcher = RandomizedSearchCV(build_model(model_name), grid, n_iter=n_iter, random_state=SEED, **options)
    else:
        searcher = GridSearchCV(build_model(model_name), grid, **options)
    searcher.fit(X, y)

    r = searcher.cv_results_
    return [{"params": params, **{f"val_{m}": float(r[f"mean_test_{m}"][i]) for m in SCORING}}
            for i, params in enumerate(r["params"])]


def evaluate_on_test(row: pd.Series, test_sources: pd.Series):
    """Refit the chosen configuration on train, predict test once."""
    data = load_features(row["preset"], row["feature"])
    model = build_model(row["model"]).set_params(**row["params"])
    model.fit(*data["train"])
    X_test, y_test = data["test"]
    pred = model.predict(X_test)

    by_source = {}
    for source in sorted(test_sources.unique()):
        mask = (test_sources == source).to_numpy()
        by_source[source] = {"n": int(mask.sum()), **classification_metrics(y_test[mask], pred[mask])}
    report = {
        "test": classification_metrics(y_test, pred),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),  # rows = true, cols = predicted
        "by_source": by_source,
    }
    return model, report


def run(presets: list[str], features: list[str] | None = None, search: str = "grid", n_iter: int = 20, out_dir=None):
    out_dir = Path(out_dir) if out_dir else ROOT / "reports" / "traditional"
    out_dir.mkdir(parents=True, exist_ok=True)
    features = features or list(FEATURE_SETS)

    # 1. Tune every model on every preset x feature set (validation only).
    rows = []
    for preset in presets:
        for feature in features:
            data = load_features(preset, feature)
            for model_name in MODEL_NAMES:
                for result in tune(model_name, data, search, n_iter):
                    rows.append({"model": model_name, "preset": preset, "feature": feature, **result})
            print(f"tuned {preset:<26} {feature}")
    results = pd.DataFrame(rows)

    # 2. Best configuration per model = highest validation macro-F1 (ties -> first tried).
    best = (results.sort_values("val_macro_f1", ascending=False, kind="stable")
                   .groupby("model", sort=False).head(1).set_index("model", drop=False))

    # 3. Evaluate each model's best configuration on test - once.
    test_sources = load_split_frames()["test"]["source"].fillna("Unknown").astype(str).reset_index(drop=True)
    test_reports, fitted = {}, {}
    for model_name, row in best.iterrows():
        fitted[model_name], test_reports[model_name] = evaluate_on_test(row, test_sources)

    # 4. Save everything.
    winner = best["val_macro_f1"].idxmax()
    best_config = {
        "selection": "highest validation macro-F1; test used once afterwards",
        "search": search,
        "overall_best_model": winner,
        "per_model": {
            name: {"preset": row["preset"], "feature": row["feature"], "params": row["params"],
                   "val_macro_f1": row["val_macro_f1"],
                   "vectorizer": f"features/traditional/{row['preset']}/{row['feature']}_vectorizer.joblib"}
            for name, row in best.iterrows()
        },
    }
    (out_dir / "best_config.json").write_text(json.dumps(best_config, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "test_metrics.json").write_text(json.dumps(test_reports, ensure_ascii=False, indent=2), encoding="utf-8")
    results.assign(params=results["params"].map(lambda p: json.dumps(p, sort_keys=True))).to_csv(
        out_dir / "results.csv", index=False, encoding="utf-8-sig")
    joblib.dump(fitted[winner], out_dir / "best_model.joblib")

    summary = pd.DataFrame({
        "preset": best["preset"], "feature": best["feature"], "params": best["params"].map(str),
        "val_macro_f1": best["val_macro_f1"].round(4),
        "test_macro_f1": [round(test_reports[m]["test"]["macro_f1"], 4) for m in best.index],
        "test_accuracy": [round(test_reports[m]["test"]["accuracy"], 4) for m in best.index],
    }).sort_values("val_macro_f1", ascending=False)
    print(f"\n{len(results)} configurations tried. Best per model:\n{summary.to_string()}")
    print(f"\nOverall best (by validation): {winner}. Saved to {out_dir}")
    return results, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--presets", nargs="+", default=["lower", "segmented"], help="preprocessing presets to compare")
    parser.add_argument("--features", nargs="+", choices=list(FEATURE_SETS), help="default: all 4")
    parser.add_argument("--search", choices=["grid", "random"], default="grid")
    parser.add_argument("--n-iter", type=int, default=20, help="settings tried per model with --search random")
    args = parser.parse_args()
    run(args.presets, args.features, args.search, args.n_iter)
