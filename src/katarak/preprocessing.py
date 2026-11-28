"""Preprocessing citra fundus."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .config import PreprocessingConfig


def read_image(path: str | Path) -> np.ndarray | None:
    """Baca gambar (BGR). Aman untuk path non-ASCII. Return None jika gagal."""
    try:
        buffer = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if buffer.size == 0:
        return None
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def crop_fundus(image_bgr: np.ndarray, threshold: int = 10) -> np.ndarray:
    """Potong bounding box area retina (buang latar hitam di sekelilingnya)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    ys, xs = np.nonzero(gray > threshold)
    if ys.size == 0:
        return image_bgr
    return image_bgr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def apply_clahe(gray: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    return clahe.apply(gray)


def preprocess(image_bgr: np.ndarray, cfg: PreprocessingConfig) -> np.ndarray:
    """BGR -> grayscale uint8 berukuran (image_size, image_size).

    Dengan default config, urutannya sama persis dengan notebook skripsi:
    resize (INTER_LINEAR) lalu konversi ke grayscale.
    """
    if cfg.crop_fundus:
        image_bgr = crop_fundus(image_bgr)
    resized = cv2.resize(image_bgr, (cfg.image_size, cfg.image_size))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    if cfg.clahe:
        gray = apply_clahe(gray)
    return gray
