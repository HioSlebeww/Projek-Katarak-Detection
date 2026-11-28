"""Registry model scikit-learn. Semua model dibungkus Pipeline."""

from __future__ import annotations

from typing import Any

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import ModelConfig

MODEL_REGISTRY: dict[str, Any] = {
    "random_forest": RandomForestClassifier,
    "extra_trees": ExtraTreesClassifier,
    "gradient_boosting": GradientBoostingClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
    "logistic_regression": LogisticRegression,
    "svm": SVC,
    "knn": KNeighborsClassifier,
}


def build_model(cfg: ModelConfig) -> Pipeline:
    if cfg.name not in MODEL_REGISTRY:
        raise ValueError(f"Model '{cfg.name}' tidak dikenal. Pilihan: {sorted(MODEL_REGISTRY)}")
    clf = MODEL_REGISTRY[cfg.name](**cfg.params)
    if cfg.name == "svm":
        # SVC tidak punya predict_proba bawaan; kalibrasi -> probabilitas untuk ROC-AUC & demo.
        clf = CalibratedClassifierCV(clf, ensemble=False)
    steps = []
    if cfg.scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("clf", clf))
    return Pipeline(steps)
