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


def read_manifest(cfg: DataConfig) -> pd.DataFrame:
    manifest = pd.read_csv(cfg.manifest)
    missing = {"relpath", "label", "class_name", "split"} - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest {cfg.manifest} tidak punya kolom: {sorted(missing)}")
    return manifest


def load_split(cfg: DataConfig, split: str) -> pd.DataFrame:
    """Muat split 'train' | 'valid' | 'test' sesuai config (folder atau manifest)."""
    if cfg.manifest:
        m = read_manifest(cfg)
        m = m[m["split"] == split]
        if m.empty:
            raise ValueError(f"Split '{split}' kosong di manifest {cfg.manifest}")
        df = pd.DataFrame({
            "split": split,
            "path": [str(Path(cfg.root) / r) for r in m["relpath"]],
            "label": m["label"].astype(int).to_numpy(),
            "class_name": m["class_name"].to_numpy(),
        })
        return df.reset_index(drop=True)
    split_dirs = {"train": cfg.train_dir, "valid": cfg.valid_dir, "test": cfg.test_dir}
    if split not in split_dirs:
        raise ValueError(f"Split tidak dikenal: {split}")
    if split_dirs[split] is None:
        raise ValueError(f"Split '{split}' tidak dikonfigurasi")
    df = scan_directory(Path(cfg.root) / split_dirs[split], cfg.classes)
    df.insert(0, "split", split)
    return df


def available_splits(cfg: DataConfig, include_test: bool = True) -> list[str]:
    if cfg.manifest:
        present = set(read_manifest(cfg)["split"])
        splits = [s for s in ("train", "valid", "test") if s in present]
    else:
        splits = ["train", "valid"] + (["test"] if cfg.test_dir else [])
    return [s for s in splits if include_test or s != "test"]
