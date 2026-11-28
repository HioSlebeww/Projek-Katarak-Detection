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


def harmonize(image_bgr: np.ndarray, size: int | None, jpeg_quality: int | None,
              blur_sigma: float | None = None) -> np.ndarray:
    """Hapus 'sidik jari' sumber: samakan resolusi efektif lalu samakan kompresi JPEG.

    Downsampling dengan INTER_AREA ke resolusi bersama membuat gambar resolusi tinggi dan rendah
    memiliki tingkat detail yang sebanding. Blur ringan menghapus artefak blok JPEG berkualitas
    rendah yang tidak hilang hanya dengan re-encode. Re-encode JPEG menyamakan artefak kompresi.
    """
    if size:
        interp = cv2.INTER_AREA if min(image_bgr.shape[:2]) >= size else cv2.INTER_CUBIC
        image_bgr = cv2.resize(image_bgr, (size, size), interpolation=interp)
    if blur_sigma:
        image_bgr = cv2.GaussianBlur(image_bgr, (0, 0), float(blur_sigma))
    if jpeg_quality:
        ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
        if ok:
            image_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return image_bgr


def preprocess(image_bgr: np.ndarray, cfg: PreprocessingConfig) -> np.ndarray:
    """BGR -> grayscale uint8 berukuran (image_size, image_size).

    Urutan: [crop ROI] -> [harmonisasi] -> resize -> grayscale -> [CLAHE].
    Dengan default config, urutannya sama persis dengan notebook skripsi:
    resize (INTER_LINEAR) lalu konversi ke grayscale.
    """
    if cfg.crop_fundus:
        image_bgr = crop_fundus(image_bgr)
    if cfg.harmonize_size or cfg.jpeg_quality or cfg.harmonize_blur:
        image_bgr = harmonize(image_bgr, cfg.harmonize_size, cfg.jpeg_quality,
                              cfg.harmonize_blur)
    resized = cv2.resize(image_bgr, (cfg.image_size, cfg.image_size))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    if cfg.clahe:
        gray = apply_clahe(gray)
    return gray
