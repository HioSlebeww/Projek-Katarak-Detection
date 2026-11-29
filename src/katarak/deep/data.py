"""Data untuk CNN: preprocessing RGB (crop + harmonisasi sama seperti GLCM), cache, Dataset."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold

from ..config import PreprocessingConfig
from ..preprocessing import apply_circle_mask, crop_fundus, harmonize, read_image
from ..sources import infer_source, patient_group

logger = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def preprocess_rgb(image_bgr: np.ndarray, cfg: PreprocessingConfig) -> np.ndarray:
    """BGR -> RGB uint8 (image_size, image_size, 3).

    Urutan: [crop] -> [masker lingkaran] -> [harmonisasi] -> resize.

    CLAHE/grayscale khusus GLCM sengaja tidak dipakai: CNN pretrained mengharapkan RGB natural.
    """
    if cfg.crop_fundus:
        image_bgr = crop_fundus(image_bgr)
    if cfg.circle_mask:
        image_bgr = apply_circle_mask(image_bgr, cfg.circle_mask)
    if cfg.harmonize_size or cfg.jpeg_quality or cfg.harmonize_blur:
        image_bgr = harmonize(image_bgr, cfg.harmonize_size, cfg.jpeg_quality, cfg.harmonize_blur)
    size = cfg.image_size
    if image_bgr.shape[:2] != (size, size):
        interp = cv2.INTER_AREA if min(image_bgr.shape[:2]) >= size else cv2.INTER_LINEAR
        image_bgr = cv2.resize(image_bgr, (size, size), interpolation=interp)
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def _load_one(path: str, cfg: PreprocessingConfig) -> np.ndarray | None:
    img = read_image(path)
    return None if img is None else preprocess_rgb(img, cfg)


def load_images(df: pd.DataFrame, cfg: PreprocessingConfig, cache_dir: str | Path | None = None,
                n_jobs: int = 8) -> tuple[pd.DataFrame, np.ndarray]:
    """Muat & preprocess semua gambar di `df` -> (df yang terbaca, array uint8 N×H×W×3).

    Hasil di-cache (.npz) per daftar path + config, jadi pembacaan lambat dari Google Drive cukup
    sekali untuk semua run/protokol.
    """
    paths = df["path"].tolist()
    cache_file = None
    if cache_dir is not None:
        h = hashlib.sha1(json.dumps([cfg.__dict__, paths], sort_keys=True).encode())
        cache_file = Path(cache_dir) / f"images_{h.hexdigest()[:16]}.npz"
        if cache_file.exists():
            data = np.load(cache_file, allow_pickle=False)
            keep = data["ok"]
            return df.loc[keep].reset_index(drop=True), data["images"]
    imgs = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(_load_one)(p, cfg) for p in paths)
    ok = np.array([i is not None for i in imgs])
    for p, good in zip(paths, ok, strict=True):
        if not good:
            logger.warning("Gambar tidak bisa dibaca, dilewati: %s", p)
    images = np.stack([i for i in imgs if i is not None]).astype(np.uint8)
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_file, images=images, ok=ok)
    return df.loc[ok].reset_index(drop=True), images


def annotate(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["source"] = df["path"].map(infer_source)
    df["group"] = df["path"].map(patient_group)
    return df


def group_holdout(labels: np.ndarray, groups: np.ndarray, frac: float,
                  seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Bagi indeks per pasien (stratified) -> (fit_idx, holdout_idx) dengan porsi ±frac."""
    n_splits = max(2, round(1 / frac))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fit_idx, hold_idx = next(cv.split(np.zeros(len(labels)), labels, groups))
    return fit_idx, hold_idx


def make_transforms(size: int, augment: bool):
    import torch
    from torchvision.transforms import v2

    tail = [v2.ToDtype(torch.float32, scale=True), v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not augment:
        return v2.Compose([v2.ToImage(), *tail])
    return v2.Compose([
        v2.ToImage(),
        v2.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True),
        v2.RandomHorizontalFlip(),
        v2.RandomRotation(15),
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        *tail,
    ])


class FundusDataset:
    """Dataset PyTorch dari array gambar yang sudah dipreprocess (di RAM)."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, transform):
        self.images, self.labels, self.transform = images, np.asarray(labels), transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i):
        import torch

        return self.transform(self.images[i]), torch.tensor(float(self.labels[i]))
