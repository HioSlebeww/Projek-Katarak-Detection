"""Training end-to-end: data -> fitur GLCM -> model -> evaluasi -> artefak."""

from __future__ import annotations

import json
import logging
import platform
import random
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_validate

from . import __version__
from .config import Config
from .data import available_splits, load_split
from .features import extract_dataset, feature_names
from .metrics import (
    bootstrap_ci,
    compute_metrics,
    format_ci,
    format_metrics,
    plot_confusion_matrix,
)
from .models import build_model
from .sources import infer_source, patient_group

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - untuk library yang masih memakai RNG global


def _positive_score(pipeline, X: pd.DataFrame) -> np.ndarray | None:
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(X)[:, 1]
    return None


def run_cv(pipeline, X: pd.DataFrame, y: np.ndarray, folds: int, seed: int,
           groups: pd.Series | None = None) -> dict:
    """Stratified k-fold. Jika `groups` diisi, gambar dari pasien yang sama (dan salinan
    file) selalu berada di fold yang sama sehingga tidak ada kebocoran antar fold."""
    min_class = int(np.bincount(y).min())
    folds = min(folds, min_class)
    if groups is not None:
        folds = min(folds, groups.nunique())
    if folds < 2:
        logger.warning("Data terlalu sedikit untuk cross-validation, dilewati.")
        return {}
    if groups is not None:
        cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    else:
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall_sensitivity": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=scoring, n_jobs=-1, groups=groups)
    result = {"folds": folds, "grouped_by_patient": groups is not None}
    for name in scoring:
        vals = scores[f"test_{name}"]
        result[name] = {"mean": float(vals.mean()), "std": float(vals.std())}
    return result


def train(cfg: Config, n_jobs: int = -1, use_cache: bool = True) -> dict:
    """Jalankan eksperimen sesuai config. Return dict metrik."""
    set_seed(cfg.seed)
    out_dir = Path(cfg.output_dir) / cfg.experiment_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cfg.output_dir) / "cache" if use_cache else None
    names = feature_names(cfg.features)

    # 1. Data + fitur
    frames: dict[str, pd.DataFrame] = {}
    splits = available_splits(cfg.data, include_test=cfg.evaluation.report_test)
    if cfg.data.manifest and not cfg.evaluation.report_test:
        logger.info("Test set dikunci (evaluation.report_test=false), tidak dievaluasi.")
    for split in splits:
        df = load_split(cfg.data, split)
        logger.info("[%s] %d gambar, distribusi: %s", split, len(df),
                    df["class_name"].value_counts().to_dict())
        frames[split] = extract_dataset(df, cfg.preprocessing, cfg.features, n_jobs, cache_dir)
        frames[split].to_csv(out_dir / f"features_{split}.csv", index=False)

    X_train, y_train = frames["train"][names], frames["train"]["label"].to_numpy()

    # 2. Cross-validation di data train
    metrics: dict = {"experiment": cfg.experiment_name, "feature_count": len(names)}
    pipeline = build_model(cfg.model)
    if cfg.evaluation.cv_folds and cfg.evaluation.cv_folds > 1:
        groups = (frames["train"]["path"].map(patient_group)
                  if cfg.evaluation.group_by_patient else None)
        metrics["cv_train"] = run_cv(pipeline, X_train, y_train, cfg.evaluation.cv_folds,
                                     cfg.seed, groups)

    # 3. Fit final + evaluasi tiap split
    pipeline.fit(X_train, y_train)
    for split, frame in frames.items():
        X, y = frame[names], frame["label"].to_numpy()
        y_pred = pipeline.predict(X)
        y_score = _positive_score(pipeline, X)
        metrics[split] = compute_metrics(y, y_pred, y_score)
        if split != "train" and y_score is not None and len(np.unique(y)) == 2:
            groups = frame["path"].map(patient_group).to_numpy()
            metrics[split]["ci95"] = bootstrap_ci(y, y_score, groups, seed=cfg.seed)
            src = frame["path"].map(infer_source)
            metrics[split]["per_source"] = (
                pd.DataFrame({"source": src, "class_name": frame["class_name"],
                              "correct": y_pred == y})
                .groupby(["source", "class_name"])["correct"].agg(["size", "mean"])
                .rename(columns={"size": "n", "mean": "accuracy"}).round(4)
                .reset_index().to_dict(orient="records"))
        if split != "train":
            plot_confusion_matrix(y, y_pred, cfg.data.classes,
                                  out_dir / f"confusion_matrix_{split}.png",
                                  f"{cfg.experiment_name} — {split}")
            preds = frame[["path", "label", "class_name"]].copy()
            preds["predicted"] = y_pred
            preds["predicted_name"] = [cfg.data.classes[i] for i in y_pred]
            if y_score is not None:
                preds[f"prob_{cfg.data.classes[1]}"] = y_score
            preds["correct"] = preds["label"] == preds["predicted"]
            preds.to_csv(out_dir / f"predictions_{split}.csv", index=False)

    # 4. Feature importance (jika model mendukung)
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        imp = pd.Series(clf.feature_importances_, index=names).sort_values(ascending=False)
        imp.rename("importance").to_csv(out_dir / "feature_importance.csv", index_label="feature")

    # 5. Simpan artefak
    bundle = {
        "pipeline": pipeline,
        "feature_names": names,
        "class_names": cfg.data.classes,
        "config": cfg.to_dict(),
        "metadata": {
            "katarak_version": __version__,
            "sklearn_version": sklearn.__version__,
            "python_version": platform.python_version(),
            "trained_at": datetime.now(timezone.utc).isoformat(),
        },
    }
    joblib.dump(bundle, out_dir / "model.joblib")
    cfg.to_yaml(out_dir / "config.yaml")
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    _print_summary(metrics, out_dir)
    return metrics


def _print_summary(metrics: dict, out_dir: Path) -> None:
    print(f"\n=== {metrics['experiment']} ({metrics['feature_count']} fitur) ===")
    cv = metrics.get("cv_train")
    if cv:
        print(f"CV {cv['folds']}-fold (train): "
              + "  ".join(f"{k}={v['mean']:.2%}±{v['std']:.2%}"
                          for k, v in cv.items() if isinstance(v, dict)))
    for split in ("valid", "test"):
        if split in metrics:
            print(f"[{split}]")
            print(format_metrics(metrics[split]))
            if metrics[split].get("ci95"):
                print(format_ci(metrics[split]))
    print(f"\nArtefak tersimpan di: {out_dir}")
