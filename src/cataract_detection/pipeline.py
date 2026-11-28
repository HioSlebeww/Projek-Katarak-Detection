"""Train, evaluate, and predict with a versioned, self-contained artifact."""

import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import __version__
from .data import CLASS_NAMES, load_dataset
from .features import extract_features, feature_names

NOTICE = "Research/portfolio only. Bukan diagnosis medis atau pengganti pemeriksaan dokter mata."


def write_json(path: str | Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def train(config: dict) -> dict:
    x_train, y_train, manifest = load_dataset(config["data"]["train_dir"], config["features"])
    classifier = RandomForestClassifier(**config["model"])
    classifier.fit(x_train, y_train)
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "package_version": __version__,
        "python_version": platform.python_version(),
        "dependencies": {
            name: version(name)
            for name in (
                "numpy",
                "opencv-python-headless",
                "scikit-image",
                "scikit-learn",
                "joblib",
                "PyYAML",
            )
        },
        "config": config,
        "feature_names": feature_names(config["features"]),
        "class_names": list(CLASS_NAMES),
        "train_counts": {name: int((y_train == i).sum()) for i, name in enumerate(CLASS_NAMES)},
        "training_manifest": manifest,
        "notice": NOTICE,
    }
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "schema_version": 1,
            "classifier": classifier,
            "features": config["features"],
            "metadata": metadata,
        },
        output / "model.joblib",
    )
    write_json(output / "metadata.json", metadata)
    return {"model_path": str(output / "model.joblib"), "train_counts": metadata["train_counts"]}


def load_artifact(path: str | Path) -> dict:
    # joblib/pickle can execute arbitrary code: only load your own trusted artifacts.
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or artifact.get("schema_version") != 1:
        raise ValueError("Unsupported model artifact; retrain with this package")
    for key in ("classifier", "features", "metadata"):
        if key not in artifact:
            raise ValueError(f"Invalid model artifact: missing {key}")
    return artifact


def cataract_probability(artifact: dict, features: np.ndarray) -> np.ndarray:
    classifier = artifact["classifier"]
    column = list(classifier.classes_).index(1)
    return classifier.predict_proba(features)[:, column]


def evaluate(model_path: str | Path, data_dir: str | Path, output_path: str | Path) -> dict:
    artifact = load_artifact(model_path)
    x_valid, y_valid, manifest = load_dataset(data_dir, artifact["features"])
    training_hashes = {row["sha256"] for row in artifact["metadata"]["training_manifest"]}
    overlap = training_hashes.intersection(row["sha256"] for row in manifest)
    if overlap:
        raise ValueError(
            f"Data leakage: {len(overlap)} exact duplicate(s) between train and evaluation"
        )
    probabilities = cataract_probability(artifact, x_valid)
    # sklearn's binary argmax resolves equal probabilities to class 0 (normal).
    predicted = (probabilities > 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_valid, predicted, labels=[0, 1]).ravel()
    report = {
        "notice": NOTICE,
        "model_path": str(Path(model_path).resolve()),
        "model_created_at": artifact["metadata"]["created_at"],
        "class_names": list(CLASS_NAMES),
        "positive_class": "cataract",
        "decision_threshold": 0.5,
        "n_samples": len(y_valid),
        "metrics": {
            "accuracy": float(accuracy_score(y_valid, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(y_valid, predicted)),
            "precision": float(precision_score(y_valid, predicted, zero_division=0)),
            "recall_sensitivity": float(recall_score(y_valid, predicted, zero_division=0)),
            "specificity": float(tn / (tn + fp)),
            "f1": float(f1_score(y_valid, predicted, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_valid, probabilities)),
        },
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "confusion_matrix_axes": {"rows": "true", "columns": "predicted"},
        "classification_report": classification_report(
            y_valid,
            predicted,
            labels=[0, 1],
            target_names=list(CLASS_NAMES),
            output_dict=True,
            zero_division=0,
        ),
        "evaluation_manifest": manifest,
    }
    write_json(output_path, report)
    return report


def predict(model_path: str | Path, image_path: str | Path) -> dict:
    artifact = load_artifact(model_path)
    features = extract_features(image_path, artifact["features"])
    probability = float(cataract_probability(artifact, features.reshape(1, -1))[0])
    return {
        "predicted_class": CLASS_NAMES[int(probability > 0.5)],
        "probabilities": {"normal": 1 - probability, "cataract": probability},
        "decision_threshold": 0.5,
        "probability_note": "Probabilitas model belum dikalibrasi; bukan kepastian diagnosis.",
        "notice": NOTICE,
    }
