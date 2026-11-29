"""Dataset sintetis kecil mirip fundus agar test berjalan tanpa dataset asli."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest


def make_fundus(rng: np.random.Generator, size: int, cataract: bool) -> np.ndarray:
    """Lingkaran 'retina' di latar hitam. Normal = tekstur tajam, katarak = buram & pucat."""
    img = rng.integers(60, 200, (size, size, 3), dtype=np.uint8)
    for _ in range(12):  # 'pembuluh darah'
        p1, p2 = rng.integers(0, size, 2), rng.integers(0, size, 2)
        cv2.line(img, tuple(int(v) for v in p1), tuple(int(v) for v in p2), (40, 30, 120), 2)
    if cataract:
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=size / 25)
        img = cv2.addWeighted(img, 0.5, np.full_like(img, 200), 0.5, 0)
    mask = np.zeros((size, size), np.uint8)
    cv2.circle(mask, (size // 2, size // 2), int(size * 0.45), 255, -1)
    img[mask == 0] = 0
    return img


@pytest.fixture(scope="session")
def synthetic_dataset(tmp_path_factory) -> Path:
    """data/raw/{train,valid}/{normal,cataract}. Kelas sengaja beda resolusi & format
    (seperti dugaan pada dataset skripsi) supaya `audit` bisa mendeteksi shortcut."""
    root = tmp_path_factory.mktemp("data") / "raw"
    rng = np.random.default_rng(0)
    for split, n in [("train", 24), ("valid", 10)]:
        for cls in ["normal", "cataract"]:
            d = root / split / cls
            d.mkdir(parents=True)
            for i in range(n):
                if cls == "normal":
                    cv2.imwrite(str(d / f"{split}_{i}_left.png"), make_fundus(rng, 160, False))
                else:
                    cv2.imwrite(str(d / f"_{i}_{split}.jpg"), make_fundus(rng, 96, True))
    (root / "train" / "normal" / "rusak.jpg").write_bytes(b"bukan gambar")
    return root
