"""Dataset bersih v2: buang salinan, split per pasien, stratifikasi kelas × sumber.

Manifest (CSV) menyimpan path RELATIF terhadap `data.root`, sehingga file yang sama bisa
dipakai di laptop maupun Colab (`--data-root /content/drive/MyDrive/datasets`).
"""

from __future__ import annotations

import hashlib
from pathlib import Path, PurePath

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .sources import infer_source, is_copy, patient_group

MANIFEST_COLUMNS = ["relpath", "label", "class_name", "source", "group", "md5", "split"]


def file_md5(path: str | Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def relative_path(path: str, root: str | Path | None = None) -> str:
    """Path relatif terhadap root. Tanpa root: ambil 3 segmen terakhir (split/kelas/file)."""
    p = PurePath(str(path).replace("\\", "/"))
    if root is not None:
        try:
            return p.relative_to(PurePath(str(root).replace("\\", "/"))).as_posix()
        except ValueError:
            pass
    return PurePath(*p.parts[-3:]).as_posix()


def _take_fold(df: pd.DataFrame, n_splits: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Ambil satu fold StratifiedGroupKFold (stratifikasi kelas×sumber, grup = pasien)."""
    strata = df["class_name"] + "|" + df["source"]
    # strata yang terlalu kecil digabung ke stratum terbesar di kelas yang sama
    counts = strata.value_counts()
    largest = {cls: counts[counts.index.str.startswith(f"{cls}|")].idxmax()
               for cls in df["class_name"].unique()}
    small = strata.map(counts) < n_splits
    strata = strata.where(~small, df["class_name"].map(largest))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rest_idx, fold_idx = next(cv.split(df, strata, groups=df["group"]))
    return rest_idx, fold_idx


def make_splits(df: pd.DataFrame, test_size: float = 0.15, val_size: float = 0.15,
                seed: int = 42) -> tuple[pd.DataFrame, dict]:
    """df wajib punya kolom: relpath, label, class_name, md5.

    Return (manifest, ringkasan). Duplikat (MD5 sama) dibuang dengan mempertahankan file asli
    (bukan 'Copy of …'). Semua gambar satu pasien selalu berada di split yang sama.
    """
    df = df.copy()
    df["source"] = df["relpath"].map(infer_source)
    df["group"] = df["relpath"].map(patient_group)
    df["_copy"] = df["relpath"].map(is_copy)
    df = df.sort_values(["_copy", "relpath"]).reset_index(drop=True)

    conflicting = df.groupby("md5")["label"].nunique()
    conflicting = conflicting[conflicting > 1].index.tolist()
    before = len(df)
    df = df[~df["md5"].isin(conflicting)].drop_duplicates("md5").reset_index(drop=True)
    # salinan yang tersisa (asli tidak ada) tetap satu grup dengan namanya yang kanonis
    n_removed = before - len(df)

    rest_idx, test_idx = _take_fold(df, max(2, round(1 / test_size)), seed)
    df.loc[test_idx, "split"] = "test"
    rest = df.loc[rest_idx]
    val_share = val_size / (1 - test_size)
    tr_idx, val_idx = _take_fold(rest.reset_index(drop=True), max(2, round(1 / val_share)), seed)
    df.loc[rest.index[val_idx], "split"] = "valid"
    df.loc[rest.index[tr_idx], "split"] = "train"

    manifest = df[MANIFEST_COLUMNS].sort_values(["split", "class_name", "relpath"])
    leaks = manifest.groupby("group")["split"].nunique()
    summary = {
        "n_input": int(before),
        "n_duplicates_removed": int(n_removed),
        "n_conflicting_label_md5": len(conflicting),
        "n_output": int(len(manifest)),
        "groups_in_multiple_splits": int((leaks > 1).sum()),
        "counts": {
            src: {f"{split}/{cls}": int(n) for (split, cls), n in row.items()}
            for src, row in pd.crosstab(manifest["source"],
                                        [manifest["split"], manifest["class_name"]]).iterrows()
        },
        "split_sizes": manifest["split"].value_counts().to_dict(),
    }
    return manifest.reset_index(drop=True), summary


def manifest_from_directory(root: str | Path, split_dirs: list[str],
                            classes: list[str]) -> pd.DataFrame:
    """Scan root/<split_dir>/<kelas>/* dan hitung MD5 tiap file."""
    from .data import scan_directory

    frames = [scan_directory(Path(root) / s, classes) for s in split_dirs]
    df = pd.concat(frames, ignore_index=True)
    df["md5"] = df["path"].map(file_md5)
    df["relpath"] = df["path"].map(lambda p: relative_path(p, root))
    return df[["relpath", "label", "class_name", "md5"]]


def manifest_from_metadata(metadata_csv: str | Path, root: str | Path | None = None,
                           classes: list[str] | None = None) -> pd.DataFrame:
    """Bangun input make_splits dari `artifacts/audit/image_metadata.csv` (tanpa membaca gambar)."""
    meta = pd.read_csv(metadata_csv)
    if "readable" in meta:
        meta = meta[meta["readable"].astype(bool)]
    meta["relpath"] = meta["path"].map(lambda p: relative_path(p, root))
    if classes:
        meta["label"] = meta["class_name"].map({c: i for i, c in enumerate(classes)})
    return meta[["relpath", "label", "class_name", "md5"]]
