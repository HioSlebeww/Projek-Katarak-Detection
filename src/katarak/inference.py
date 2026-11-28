"""Memuat model tersimpan, prediksi gambar baru, dan evaluasi di folder berlabel."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from .config import FeatureConfig, PreprocessingConfig
from .data import IMAGE_EXTENSIONS, scan_directory
from .features import extract_dataset
from .metrics import compute_metrics


class CataractClassifier:
    """Pembungkus model untuk inferensi (dipakai CLI, dan nanti API/web demo)."""

    def __init__(self, bundle: dict):
        self.pipeline = bundle["pipeline"]
        self.feature_names: list[str] = bundle["feature_names"]
        self.class_names: list[str] = bundle["class_names"]
        cfg = bundle["config"]
        self.pre_cfg = PreprocessingConfig(**cfg["preprocessing"])
        self.feat_cfg = FeatureConfig(**cfg["features"])
        self.metadata = bundle.get("metadata", {})

    @classmethod
    def load(cls, path: str | Path) -> CataractClassifier:
        return cls(joblib.load(path))

    def predict_frame(self, df: pd.DataFrame, n_jobs: int = 1) -> pd.DataFrame:
        feats = extract_dataset(df, self.pre_cfg, self.feat_cfg, n_jobs=n_jobs)
        X = feats[self.feature_names]
        proba = self.pipeline.predict_proba(X)
        pred = proba.argmax(axis=1)
        out = feats.drop(columns=self.feature_names).copy()
        out["predicted"] = pred
        out["predicted_name"] = [self.class_names[i] for i in pred]
        out[f"prob_{self.class_names[1]}"] = proba[:, 1]
        out["confidence"] = proba.max(axis=1)
        return out

    def predict_paths(self, paths: list[str | Path], n_jobs: int = 1) -> pd.DataFrame:
        return self.predict_frame(pd.DataFrame({"path": [str(p) for p in paths]}), n_jobs)

    def evaluate_directory(
        self, directory: str | Path, n_jobs: int = -1
    ) -> tuple[dict, pd.DataFrame]:
        df = scan_directory(directory, self.class_names)
        preds = self.predict_frame(df, n_jobs=n_jobs)
        y = preds["label"].to_numpy()
        metrics = compute_metrics(y, preds["predicted"].to_numpy(),
                                  preds[f"prob_{self.class_names[1]}"].to_numpy())
        return metrics, preds


def collect_images(inputs: list[str | Path]) -> list[Path]:
    """Terima daftar file dan/atau folder, kembalikan semua file gambar (rekursif untuk folder)."""
    paths: list[Path] = []
    for item in map(Path, inputs):
        if item.is_dir():
            paths += sorted(p for p in item.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
        elif item.is_file():
            paths.append(item)
        else:
            raise FileNotFoundError(item)
    return paths

