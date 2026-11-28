"""Deterministic directory loading with exact-file duplicate detection."""

import hashlib
from pathlib import Path

import numpy as np

from .features import extract_features

CLASS_NAMES = ("normal", "cataract")  # Fixed: 0=normal, 1=cataract (positive).
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_dataset(root: str | Path, features: dict) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")
    unexpected = {p.name for p in root.iterdir() if p.is_dir()} - set(CLASS_NAMES)
    if unexpected:
        raise ValueError(f"Unexpected class directories: {sorted(unexpected)}")
    rows, labels, manifest = [], [], []
    seen = set()
    for label, name in enumerate(CLASS_NAMES):
        class_dir = root / name
        paths = sorted(
            p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        if not paths:
            raise ValueError(f"No supported images in {class_dir}; both classes are required")
        for path in paths:
            digest = file_hash(path)
            if digest in seen:
                raise ValueError(f"Duplicate image bytes inside dataset: {path}")
            seen.add(digest)
            rows.append(extract_features(path, features))
            labels.append(label)
            manifest.append(
                {"path": path.relative_to(root).as_posix(), "label": name, "sha256": digest}
            )
    return np.asarray(rows), np.asarray(labels), manifest
