"""
MACHINE LEARNING MODEL CONFIGURATION

Purpose:
    Define traditional Machine Learning classifiers and their
    hyperparameter search spaces for Vietnamese Clickbait Detection.

Main Tasks:
    1. Provide four classification models:
       - Majority Classifier (Baseline)
       - Multinomial Naive Bayes
       - Logistic Regression
       - Linear Support Vector Machine (SVM)
    2. Initialize models with consistent configurations.
    3. Define hyperparameter grids for model optimization.
    4. Ensure reproducibility using a fixed random seed.

Experimental Objective:
    Compare different ML classifiers and optimize their
    hyperparameters to identify the best-performing model.

"""

from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

SEED = 42


def build_model(name: str):
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "naive_bayes":
        return MultinomialNB()
    if name == "logistic_regression":
        return LogisticRegression(solver="liblinear", max_iter=5000, random_state=SEED)
    if name == "linear_svm":
        return LinearSVC(max_iter=20000, random_state=SEED)
    raise ValueError(f"Unknown model '{name}'. Choose from {list(PARAM_GRIDS)}")

PARAM_GRIDS = {
    "majority": {},
    "naive_bayes": {
        # alpha: Smoothing parameter to prevent zero probabilities.
        # Small alpha -> less smoothing.
        # Large alpha -> more smoothing.
        "alpha": [0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0],
    },
    "logistic_regression": {
        # C: Inverse regularization strength.
        # Small C -> stronger regularization (less overfitting).
        # Large C -> weaker regularization (higher overfitting risk).
        "C": [0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0],
        # None: Equal class weights.
        # balanced: Higher weights for minority classes.
        "class_weight": [None, "balanced"],
    },
    "linear_svm": {
        # C: Controls regularization and margin violation penalties.
        # Small C -> stronger regularization, more margin violations allowed.
        # Large C -> weaker regularization, higher penalty for violations.
        "C": [0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0],
        "class_weight": [None, "balanced"],
    },
}

MODEL_NAMES = list(PARAM_GRIDS)
