"""Membaca struktur folder dataset menjadi tabel (path, label)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import DataConfig

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def scan_directory(split_dir: str | Path, classes: list[str]) -> pd.DataFrame:
    """Scan `split_dir/<kelas>/*` dan kembalikan DataFrame [path, label, class_name].

    Urutan file diurutkan agar hasil deterministik (os.listdir di notebook tidak terurut).
    """
    split_dir = Path(split_dir)
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {split_dir}")

    rows = []
    for label, class_name in enumerate(classes):
        class_dir = split_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Folder kelas tidak ditemukan: {class_dir}")
        for path in sorted(class_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                rows.append({"path": str(path), "label": label, "class_name": class_name})

    if not rows:
        raise ValueError(f"Tidak ada gambar di {split_dir}")
    return pd.DataFrame(rows)


def load_split(cfg: DataConfig, split: str) -> pd.DataFrame:
    """Muat split 'train' | 'valid' | 'test' sesuai config."""
    split_dirs = {"train": cfg.train_dir, "valid": cfg.valid_dir, "test": cfg.test_dir}
    if split not in split_dirs:
        raise ValueError(f"Split tidak dikenal: {split}")
    if split_dirs[split] is None:
        raise ValueError(f"Split '{split}' tidak dikonfigurasi")
    df = scan_directory(Path(cfg.root) / split_dirs[split], cfg.classes)
    df.insert(0, "split", split)
    return df


def available_splits(cfg: DataConfig) -> list[str]:
    splits = ["train", "valid"]
    if cfg.test_dir:
        splits.append("test")
    return splits
