"""Audit dataset: deteksi kebocoran data (duplikat antar split) dan bias sumber data.

Pertanyaan yang dijawab:
1. Apakah ada gambar yang sama/hampir sama di train dan valid/test? (data leakage)
2. Apakah kelas bisa ditebak HANYA dari metadata file (resolusi, ukuran file, format)?
   Jika ya, kemungkinan besar tiap kelas berasal dari sumber/kamera berbeda dan model
   berisiko mempelajari "sumber gambar", bukan kataraknya (shortcut learning).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from .config import Config
from .data import available_splits, load_split
from .preprocessing import read_image
from .sources import infer_source, is_copy, patient_group

METADATA_FEATURES = ["width", "height", "aspect_ratio", "file_size_kb", "bytes_per_pixel",
                     "is_png", "black_border_ratio"]


def _dhash(gray: np.ndarray, size: int = 8) -> np.ndarray:
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


def image_metadata(path: str) -> dict:
    p = Path(path)
    raw = p.read_bytes()
    row = {
        "md5": hashlib.md5(raw).hexdigest(),
        "ext": p.suffix.lower(),
        "file_size_kb": len(raw) / 1024,
        "is_png": int(p.suffix.lower() == ".png"),
    }
    img = read_image(p)
    if img is None:
        row.update(readable=False)
        return row
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    row.update(
        readable=True,
        width=w,
        height=h,
        aspect_ratio=w / h,
        bytes_per_pixel=len(raw) / (w * h),
        black_border_ratio=float((gray <= 10).mean()),
        dhash=_dhash(gray),
    )
    return row


def find_near_duplicates(df: pd.DataFrame, max_distance: int = 4) -> pd.DataFrame:
    """Pasangan gambar dengan jarak Hamming dHash <= max_distance, di split yang berbeda."""
    d = df[df["readable"]].reset_index(drop=True)
    if len(d) < 2:
        return pd.DataFrame(columns=["path_a", "split_a", "path_b", "split_b", "distance"])
    bits = np.stack(d["dhash"].to_numpy()).astype(np.float32)
    n_bits = bits.shape[1]
    same = bits @ bits.T + (1 - bits) @ (1 - bits).T
    dist = n_bits - same
    ii, jj = np.where(np.triu(dist <= max_distance, k=1))
    rows = []
    for i, j in zip(ii, jj, strict=True):
        if d.at[i, "split"] != d.at[j, "split"]:
            rows.append({"path_a": d.at[i, "path"], "split_a": d.at[i, "split"],
                         "class_a": d.at[i, "class_name"], "path_b": d.at[j, "path"],
                         "split_b": d.at[j, "split"], "class_b": d.at[j, "class_name"],
                         "distance": int(dist[i, j])})
    return pd.DataFrame(rows)


def metadata_shortcut_score(df: pd.DataFrame, seed: int = 42) -> dict:
    """Akurasi CV classifier yang hanya melihat metadata file (bukan isi gambar)."""
    d = df[df["readable"]]
    X, y = d[METADATA_FEATURES].to_numpy(dtype=float), d["label"].to_numpy()
    folds = min(5, int(np.bincount(y).min()))
    if folds < 2:
        return {}
    clf = RandomForestClassifier(n_estimators=200, random_state=seed)
    scores = cross_val_score(clf, X, y, cv=StratifiedKFold(folds, shuffle=True, random_state=seed))
    clf.fit(X, y)
    importance = dict(zip(METADATA_FEATURES, clf.feature_importances_.round(4).tolist(),
                          strict=True))
    return {"cv_accuracy_mean": float(scores.mean()), "cv_accuracy_std": float(scores.std()),
            "folds": folds, "feature_importance": importance}


def run_audit(cfg: Config, out_dir: str | Path | None = None) -> dict:
    out_dir = Path(out_dir or Path(cfg.output_dir) / "audit")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.concat([load_split(cfg.data, s) for s in available_splits(cfg.data)],
                   ignore_index=True)
    meta = pd.DataFrame([image_metadata(p) for p in df["path"]])
    df = pd.concat([df, meta], axis=1)

    unreadable = df.loc[~df["readable"], "path"].tolist()
    readable = df[df["readable"]]

    summary = (
        readable.groupby(["split", "class_name"])
        .agg(n=("path", "size"), width_median=("width", "median"),
             height_median=("height", "median"), width_min=("width", "min"),
             width_max=("width", "max"), file_kb_median=("file_size_kb", "median"),
             black_border_median=("black_border_ratio", "median"))
        .round(3)
    )
    formats = df.groupby(["class_name", "ext"]).size().unstack(fill_value=0)

    md5_groups = df.groupby("md5")
    exact_dups = [g["path"].tolist() for _, g in md5_groups if len(g) > 1]
    cross_split_exact = [g for _, g in md5_groups if g["split"].nunique() > 1]
    near = find_near_duplicates(df)
    shortcut = metadata_shortcut_score(df, cfg.seed)

    df["source"] = df["path"].map(infer_source)
    df["is_copy"] = df["path"].map(is_copy)
    df["group"] = df["path"].map(patient_group)
    sources = pd.crosstab(df["source"], [df["class_name"], df["split"]])
    split_groups = df.groupby("split")["group"].apply(set)
    leaked_patients = sorted(
        g for g in set.intersection(*split_groups) if "." not in g
    ) if len(split_groups) > 1 else []
    near_summary = {}
    if len(near):
        near = near.assign(same_class=near["class_a"] == near["class_b"])
        near_summary = {
            int(d): {"pairs": int(len(g)), "cross_class": int((~g["same_class"]).sum())}
            for d, g in near.groupby("distance")
        }

    df.drop(columns=["dhash"], errors="ignore").to_csv(out_dir / "image_metadata.csv", index=False)
    near.to_csv(out_dir / "near_duplicates_cross_split.csv", index=False)

    result = {
        "n_images": int(len(df)),
        "unreadable": unreadable,
        "exact_duplicate_groups": len(exact_dups),
        "exact_duplicates_cross_split": len(cross_split_exact),
        "near_duplicates_cross_split": int(len(near)),
        "near_duplicates_by_distance": near_summary,
        "manual_copies": int(df["is_copy"].sum()),
        "patients_across_splits": len(leaked_patients),
        "patients_across_splits_examples": leaked_patients[:20],
        "metadata_shortcut": shortcut,
    }
    with open(out_dir / "audit.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    report = _render_report(result, summary, formats, sources)
    (out_dir / "audit_report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"\nLaporan lengkap: {out_dir}")
    return result


def _render_report(
    result: dict, summary: pd.DataFrame, formats: pd.DataFrame, sources: pd.DataFrame
) -> str:
    sc = result["metadata_shortcut"]
    md = (lambda t: t.to_markdown()) if _has_tabulate() else (lambda t: t.to_string())
    lines = [
        "# Laporan Audit Dataset",
        "",
        f"- Total gambar: **{result['n_images']}**  (tidak terbaca: {len(result['unreadable'])})",
        f"- Grup duplikat persis (MD5): **{result['exact_duplicate_groups']}**",
        f"- Duplikat persis lintas split (leakage): **{result['exact_duplicates_cross_split']}**",
        f"- Near-duplicate lintas split (dHash ≤ 4): **{result['near_duplicates_cross_split']}**"
        + "".join(f"\n  - jarak {d}: {v['pairs']} pasang ({v['cross_class']} beda kelas)"
                  for d, v in result["near_duplicates_by_distance"].items()),
        f"- File salinan manual (`Copy of …`, `… (1)`): **{result['manual_copies']}**",
        f"- Pasien yang muncul di lebih dari satu split: **{result['patients_across_splits']}**",
        "",
        "> Catatan: dHash 64-bit kurang diskriminatif untuk citra fundus (semuanya lingkaran di",
        "> latar hitam). Pasangan *beda kelas* hampir pasti false positive; fokus pada jarak 0–1.",
        "",
        "## Dugaan sumber dataset (dari pola nama file)",
        "",
        md(sources),
        "",
        "## Statistik per split & kelas",
        "",
        md(summary),
        "",
        "## Format file per kelas",
        "",
        md(formats),
        "",
        "## Uji shortcut: menebak kelas hanya dari metadata file",
        "",
    ]
    if sc:
        acc = sc["cv_accuracy_mean"]
        lines.append(f"Akurasi CV {sc['folds']}-fold: **{acc:.2%} ± {sc['cv_accuracy_std']:.2%}**")
        lines.append("")
        if acc >= 0.85:
            verdict = ("⚠️ TINGGI — kelas sangat mudah ditebak dari metadata. Kemungkinan besar "
                       "kelas berasal dari sumber berbeda; hasil model gambar perlu dicurigai "
                       "dan diverifikasi (mis. Grad-CAM, normalisasi resolusi, data eksternal).")
        elif acc >= 0.65:
            verdict = "⚠️ SEDANG — ada indikasi perbedaan sumber antar kelas."
        else:
            verdict = "✅ RENDAH — metadata tidak banyak membedakan kelas."
        lines += [verdict, "", "Feature importance metadata:", ""]
        lines += [f"- `{k}`: {v}" for k, v in
                  sorted(sc["feature_importance"].items(), key=lambda kv: -kv[1])]
    return "\n".join(lines) + "\n"


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
    except ImportError:
        return False
    return True


def rim_audit(manifest: str | Path, data_root: str | Path, out_dir: str | Path,
              splits: tuple[str, ...] = ("train", "valid"), threshold: float = 0.05) -> dict:
    """Audit artefak tepi masker fundus ("notch") per sumber × kelas (Fase 3).

    Grad-CAM menunjukkan CNN kadang menyorot tonjolan kecil di tepi lingkaran fundus. Jika
    tonjolan ini lebih sering di satu kelas, ia adalah shortcut. Default hanya train+valid —
    test set tetap terkunci.
    """
    from sklearn.metrics import roc_auc_score

    from .preprocessing import crop_fundus, rim_notch_score

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(manifest)
    df = df[df["split"].isin(splits)].reset_index(drop=True)
    scores = []
    for rel in df["relpath"]:
        img = read_image(Path(data_root) / rel)
        scores.append(np.nan if img is None else rim_notch_score(crop_fundus(img)))
    df["notch_score"] = scores
    df["notch"] = df["notch_score"] > threshold
    df.to_csv(out_dir / "rim_notch.csv", index=False)

    ok = df.dropna(subset=["notch_score"])
    by_group = (ok.groupby(["source", "class_name"])
                .agg(n=("notch", "size"), notch_rate=("notch", "mean"),
                     score_median=("notch_score", "median"))
                .round(4).reset_index())
    by_class = ok.groupby("class_name")["notch"].mean().round(4).to_dict()

    def auc(d: pd.DataFrame) -> float | None:
        return round(float(roc_auc_score(d["label"], d["notch_score"])), 4) \
            if d["label"].nunique() == 2 else None

    summary = {
        "splits": list(splits),
        "threshold": threshold,
        "n": int(len(ok)),
        "n_unreadable": int(df["notch_score"].isna().sum()),
        "notch_rate_by_class": by_class,
        # AUC skor notch saja untuk menebak label: 0.5 = tidak informatif.
        "label_auc_all": auc(ok),
        "label_auc_within_odir": auc(ok[ok["source"] == "odir"]),
        "by_source_class": by_group.to_dict(orient="records"),
    }
    (out_dir / "rim_notch.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
