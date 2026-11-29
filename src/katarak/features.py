"""Ekstraksi fitur tekstur GLCM (Gray Level Co-occurrence Matrix)."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from skimage.feature import graycomatrix, graycoprops

from .config import FeatureConfig, PreprocessingConfig
from .preprocessing import preprocess, read_image

logger = logging.getLogger(__name__)

SKIMAGE_PROPS = {"contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"}
CUSTOM_PROPS = {"entropy"}
AGGREGATES = {"none", "mean", "mean_range"}


def _validate(cfg: FeatureConfig) -> None:
    bad = set(cfg.properties) - SKIMAGE_PROPS - CUSTOM_PROPS
    if bad:
        raise ValueError(f"Properti GLCM tidak didukung: {sorted(bad)}")
    if cfg.aggregate not in AGGREGATES:
        raise ValueError(f"aggregate harus salah satu dari {sorted(AGGREGATES)}")
    if not 2 <= cfg.levels <= 256:
        raise ValueError("levels harus di antara 2 dan 256")


def _fmt_angle(deg: float) -> str:
    return str(int(deg)) if float(deg).is_integer() else str(deg)


def feature_names(cfg: FeatureConfig) -> list[str]:
    """Nama kolom fitur, urutannya konsisten dengan `glcm_features`."""
    _validate(cfg)
    single = len(cfg.distances) == 1 and len(cfg.angles) == 1
    names: list[str] = []
    for prop in cfg.properties:
        for d in cfg.distances:
            if cfg.aggregate == "none":
                for a in cfg.angles:
                    names.append(prop if single else f"{prop}_d{d}_a{_fmt_angle(a)}")
            elif cfg.aggregate == "mean":
                names.append(f"{prop}_d{d}_mean")
            else:
                names += [f"{prop}_d{d}_mean", f"{prop}_d{d}_range"]
    return names


def _entropy(glcm: np.ndarray) -> np.ndarray:
    """Entropi per (distance, angle). glcm berbentuk (L, L, D, A) dan sudah ternormalisasi."""
    p = glcm.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(p > 0, np.log2(p), 0.0)
    return -(p * logp).sum(axis=(0, 1))


def glcm_features(gray: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    """Hitung vektor fitur GLCM dari citra grayscale uint8."""
    _validate(cfg)
    if gray.dtype != np.uint8:
        raise TypeError("Input harus grayscale uint8")

    img = gray
    if cfg.levels < 256:
        img = (gray.astype(np.uint16) * cfg.levels // 256).astype(np.uint8)

    glcm = graycomatrix(
        img,
        distances=list(cfg.distances),
        angles=[np.deg2rad(a) for a in cfg.angles],
        levels=cfg.levels,
        symmetric=True,
        normed=True,
    )

    values: list[float] = []
    for prop in cfg.properties:
        mat = _entropy(glcm) if prop == "entropy" else graycoprops(glcm, prop)  # (D, A)
        for i in range(len(cfg.distances)):
            row = mat[i]
            if cfg.aggregate == "none":
                values.extend(row.tolist())
            elif cfg.aggregate == "mean":
                values.append(float(row.mean()))
            else:
                values += [float(row.mean()), float(row.max() - row.min())]
    return np.asarray(values, dtype=np.float64)


def extract_from_path(
    path: str | Path, pre_cfg: PreprocessingConfig, feat_cfg: FeatureConfig
) -> np.ndarray | None:
    image = read_image(path)
    if image is None:
        return None
    return glcm_features(preprocess(image, pre_cfg), feat_cfg)


def _cache_key(paths: list[str], pre_cfg: PreprocessingConfig, feat_cfg: FeatureConfig) -> str:
    h = hashlib.sha1()
    h.update(json.dumps([pre_cfg.__dict__, feat_cfg.__dict__], sort_keys=True).encode())
    for p in paths:
        st = Path(p).stat()
        h.update(f"{p}|{st.st_size}|{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


def extract_dataset(
    df: pd.DataFrame,
    pre_cfg: PreprocessingConfig,
    feat_cfg: FeatureConfig,
    n_jobs: int = -1,
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Ekstrak fitur untuk semua baris `df` (kolom wajib: path).

    Return: df asli + kolom fitur. Gambar yang gagal dibaca dibuang (dengan warning).
    Jika `cache_dir` diisi, hasil disimpan sebagai CSV agar eksperimen berikutnya instan.
    """
    names = feature_names(feat_cfg)
    paths = df["path"].tolist()

    cache_file = None
    if cache_dir is not None:
        cache_file = Path(cache_dir) / f"features_{_cache_key(paths, pre_cfg, feat_cfg)}.csv"
        if cache_file.exists():
            logger.info("Memakai cache fitur: %s", cache_file)
            return pd.read_csv(cache_file)

    results = Parallel(n_jobs=n_jobs)(
        delayed(extract_from_path)(p, pre_cfg, feat_cfg) for p in paths
    )

    ok = [r is not None for r in results]
    failed = [p for p, good in zip(paths, ok, strict=True) if not good]
    for p in failed:
        logger.warning("Gambar tidak bisa dibaca, dilewati: %s", p)

    out = df.loc[ok].reset_index(drop=True)
    feats = pd.DataFrame([r for r in results if r is not None], columns=names)
    out = pd.concat([out, feats], axis=1)

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(cache_file, index=False)
    return out
