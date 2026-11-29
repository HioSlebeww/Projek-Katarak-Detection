"""Menemukan file model untuk serving: path lokal, atau unduh dari URL dengan verifikasi SHA-256.

Model (16 MB) sengaja tidak di-commit ke git. Untuk deploy (Docker/HF Spaces) set salah satu:
- ``KATARAK_MODEL_PATH``: path lokal ke ``model.pt``;
- ``KATARAK_MODEL_URL`` (+ ``KATARAK_MODEL_SHA256`` sangat disarankan): mis. aset GitHub Release.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

from ..deep.predictor import file_sha256

logger = logging.getLogger(__name__)

DEFAULT_PATH = Path("artifacts/v3_cnn_masked/model.pt")
CACHE_DIR = Path(os.environ.get("KATARAK_CACHE", Path.home() / ".cache" / "katarak"))


def download(url: str, sha256: str | None = None, cache_dir: Path = CACHE_DIR) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    name = f"{sha256[:12]}_model.pt" if sha256 else Path(url.split("?")[0]).name or "model.pt"
    target = cache_dir / name
    if target.exists() and (sha256 is None or file_sha256(target) == sha256):
        return target
    logger.info("Mengunduh model dari %s", url)
    with tempfile.NamedTemporaryFile(dir=cache_dir, delete=False) as tmp:
        with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 (URL dari operator)
            shutil.copyfileobj(r, tmp)
    tmp_path = Path(tmp.name)
    if sha256 and (got := file_sha256(tmp_path)) != sha256:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(f"SHA-256 model tidak cocok: {got} != {sha256}")
    tmp_path.replace(target)
    return target


def resolve_model(path: str | Path | None = None, url: str | None = None,
                  sha256: str | None = None) -> Path:
    """Urutan: argumen path → env KATARAK_MODEL_PATH → argumen/env URL → path default."""
    path = path or os.environ.get("KATARAK_MODEL_PATH")
    if path:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Model tidak ditemukan: {p}")
        return p
    url = url or os.environ.get("KATARAK_MODEL_URL")
    if url:
        return download(url, sha256 or os.environ.get("KATARAK_MODEL_SHA256"))
    if DEFAULT_PATH.exists():
        return DEFAULT_PATH
    raise FileNotFoundError(
        "Model tidak ditemukan. Set KATARAK_MODEL_PATH atau KATARAK_MODEL_URL "
        f"(default yang dicari: {DEFAULT_PATH})."
    )
