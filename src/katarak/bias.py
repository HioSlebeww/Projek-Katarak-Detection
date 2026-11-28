"""Protokol evaluasi yang mengontrol bias sumber data, duplikat, dan kebocoran pasien.

Bekerja dari `features_*.csv` hasil `katarak train`, jadi tidak perlu membaca gambar lagi.

Protokol:
  A. original      — split asli train -> valid (angka yang dilaporkan di skripsi)
  B. clean_cv      — train+valid digabung, duplikat dibuang, CV dikelompokkan per pasien
  C. single_source — CV hanya di sumber yang punya KEDUA kelas (mis. ODIR). Kelas tidak lagi
                     identik dengan sumber -> estimasi sinyal katarak yang lebih jujur
  D. cross_source  — latih di sumber lain, uji di sumber tersebut (generalisasi ke sumber baru)
  E. source_probe  — seberapa mudah fitur menebak SUMBER gambar di dalam kelas yang sama
                     (tinggi = fitur menyimpan "sidik jari" sumber/kamera)
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from .config import ModelConfig
from .metrics import compute_metrics
from .models import build_model
from .sources import canonical_name, infer_source, patient_group

META_COLS = {"split", "path", "label", "class_name"}


def load_experiment(exp_dir: str | Path) -> tuple[pd.DataFrame, list[str], ModelConfig, str]:
    exp_dir = Path(exp_dir)
    # test set terkunci: features_test.csv (jika ada dari evaluasi akhir) tidak pernah dimuat
    frames = [pd.read_csv(f) for f in sorted(exp_dir.glob("features_*.csv"))
              if f.stem != "features_test"]
    if not frames:
        raise FileNotFoundError(f"Tidak ada features_*.csv di {exp_dir}")
    df = pd.concat(frames, ignore_index=True)
    feats = [c for c in df.columns if c not in META_COLS]
    model_cfg = ModelConfig()
    name = exp_dir.name
    cfg_file = exp_dir / "config.yaml"
    if cfg_file.exists():
        raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
        model_cfg = ModelConfig(**raw.get("model", {}))
        name = raw.get("experiment_name", name)
    return df, feats, model_cfg, name


def annotate(df: pd.DataFrame, metadata: pd.DataFrame | None = None) -> pd.DataFrame:
    """Tambah kolom source, group (pasien), dan dup_key (untuk membuang salinan)."""
    df = df.copy()
    df["source"] = df["path"].map(infer_source)
    df["group"] = df["path"].map(patient_group)
    if metadata is not None and "md5" in metadata:
        df = df.merge(metadata[["path", "md5"]], on="path", how="left")
        df["dup_key"] = df["md5"].fillna(df["path"])
    else:  # fallback: salinan dikenali dari nama file
        df["dup_key"] = df["class_name"] + "/" + df["path"].map(canonical_name)
    return df


def _cv_scores(model, X, y, groups, seed: int, folds: int = 5) -> np.ndarray:
    folds = min(folds, int(np.bincount(y).min()), len(np.unique(groups)))
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    return cross_val_predict(clone(model), X, y, groups=groups, cv=cv,
                             method="predict_proba")[:, 1]


def _summ(y, score) -> dict:
    y = np.asarray(y)
    return compute_metrics(y, (np.asarray(score) >= 0.5).astype(int), np.asarray(score))


def run_protocols(df: pd.DataFrame, feats: list[str], model_cfg: ModelConfig,
                  seed: int = 42, min_per_class: int = 30) -> dict:
    model = build_model(model_cfg)
    out: dict = {}

    # A. split asli
    if {"train", "valid"} <= set(df["split"]):
        tr, va = df[df["split"] == "train"], df[df["split"] == "valid"]
        m = clone(model).fit(tr[feats], tr["label"])
        score = m.predict_proba(va[feats])[:, 1]
        out["A_original"] = _summ(va["label"], score)
        va = va.assign(correct=(score >= 0.5).astype(int) == va["label"])
        out["A_per_source"] = (
            va.groupby(["source", "class_name"])["correct"].agg(["size", "mean"])
            .rename(columns={"size": "n", "mean": "accuracy"}).round(4)
            .reset_index().to_dict(orient="records")
        )

    # B. bersih: dedup + group CV
    clean = df.drop_duplicates("dup_key").reset_index(drop=True)
    out["n_duplicates_removed"] = int(len(df) - len(clean))
    tr_g = set(df.loc[df["split"] == "train", "group"])
    va_g = set(df.loc[df["split"] == "valid", "group"])
    # grup tanpa titik = ID pasien (grup per-file berisi nama file berekstensi)
    out["patients_in_train_and_valid"] = sum("." not in g for g in tr_g & va_g)
    score = _cv_scores(model, clean[feats], clean["label"].to_numpy(), clean["group"], seed)
    out["B_clean_group_cv"] = _summ(clean["label"], score)

    # komposisi sumber
    comp = pd.crosstab(clean["source"], clean["class_name"])
    out["source_composition"] = comp.to_dict(orient="index")
    mixed = [s for s, row in comp.iterrows() if (row >= min_per_class).sum() == comp.shape[1]]

    # C & D per sumber campuran
    out["C_single_source"], out["D_cross_source"] = {}, {}
    for src in mixed:
        sub = clean[clean["source"] == src].reset_index(drop=True)
        score = _cv_scores(model, sub[feats], sub["label"].to_numpy(), sub["group"], seed)
        out["C_single_source"][src] = _summ(sub["label"], score)
        rest = clean[clean["source"] != src]
        if rest["label"].nunique() == 2:
            m = clone(model).fit(rest[feats], rest["label"])
            out["D_cross_source"][src] = _summ(sub["label"], m.predict_proba(sub[feats])[:, 1])

    # E. probe sumber di dalam kelas
    out["E_source_probe"] = []
    for label, cls in clean.groupby("label")["class_name"].first().items():
        sub = clean[clean["label"] == label]
        top = sub["source"].value_counts()
        top = top[top >= min_per_class].index[:2].tolist()
        if len(top) < 2:
            continue
        sub = sub[sub["source"].isin(top)].reset_index(drop=True)
        y = (sub["source"] == top[0]).astype(int).to_numpy()
        score = _cv_scores(model, sub[feats], y, sub["group"], seed)
        out["E_source_probe"].append({
            "class": cls, "sources": top, "n": int(len(sub)),
            "accuracy": float(((score >= 0.5) == y).mean()),
            "roc_auc": float(roc_auc_score(y, score)),
            "median_abs_d": source_effect_size(sub[feats].to_numpy(float), y),
        })
    return out


def source_effect_size(X: np.ndarray, y: np.ndarray) -> float:
    """Median |Cohen's d| antar fitur untuk perbedaan dua sumber.

    Melengkapi probe AUC yang cepat jenuh di 1,0: d mengukur SEBERAPA BESAR pergeseran fitur
    akibat sumber relatif terhadap variasi alami antar gambar.
    """
    a, b = X[y == 1], X[y == 0]
    pooled = np.sqrt((a.var(0, ddof=1) + b.var(0, ddof=1)) / 2) + 1e-12
    return float(np.median(np.abs(a.mean(0) - b.mean(0)) / pooled))


def _row(name: str, m: dict) -> str:
    return (f"| {name} | {m['n_samples']} | {m['accuracy']:.1%} | {m['recall_sensitivity']:.1%} "
            f"| {m['specificity']:.1%} | {m['f1']:.1%} | {m['roc_auc']:.3f} |")


def summary_table(results: dict[str, dict]) -> list[str]:
    """Satu baris per eksperimen: metrik utama tiap protokol + probe sumber."""
    def pct(m: dict | None, key: str = "accuracy") -> str:
        return f"{m[key]:.1%}" if m else "–"

    lines = ["## Ringkasan antar eksperimen", "",
             "| Eksperimen | A. train→valid | B. bersih | C. satu sumber "
             "| D. lintas sumber (acc / sens) | E. probe AUC (normal / katarak) ↓ "
             "| E. median abs(d) sumber ↓ |",
             "|---|---|---|---|---|---|---|"]
    for exp, r in results.items():
        c = next(iter(r["C_single_source"].values()), None)
        d = next(iter(r["D_cross_source"].values()), None)
        probe = {p["class"]: p["roc_auc"] for p in r["E_source_probe"]}
        probe_txt = " / ".join(f"{v:.3f}" for v in probe.values()) or "–"
        d_txt = " / ".join(f"{p['median_abs_d']:.2f}" for p in r["E_source_probe"]
                           if "median_abs_d" in p) or "–"
        lines.append(
            f"| `{exp}` | {pct(r.get('A_original'))} | {pct(r['B_clean_group_cv'])} | {pct(c)} "
            f"| {pct(d)} / {pct(d, 'recall_sensitivity')} | {probe_txt} | {d_txt} |")
    lines += ["", "C/D dihitung pada sumber yang memiliki kedua kelas (ODIR). "
              "E: makin rendah makin baik (fitur makin sedikit menyimpan sidik jari sumber); "
              "abs(d) = median effect size pergeseran fitur antar sumber di dalam kelas yang sama.",
              ""]
    return lines


def render(results: dict[str, dict]) -> str:
    lines = ["# Laporan Evaluasi Terkontrol Bias", ""]
    if len(results) > 1:
        lines += summary_table(results)
    for exp, r in results.items():
        lines += [f"## Eksperimen `{exp}`", "",
                  f"- Duplikat dibuang: **{r['n_duplicates_removed']}**",
                  f"- Pasien yang matanya ada di train **dan** valid: "
                  f"**{r['patients_in_train_and_valid']}**", "",
                  "| Protokol | n | Akurasi | Sensitivity | Specificity | F1 | ROC-AUC |",
                  "|---|---|---|---|---|---|---|"]
        if "A_original" in r:
            lines.append(_row("A. train → valid (split dari config)", r["A_original"]))
        lines.append(_row("B. Bersih: dedup + CV per pasien", r["B_clean_group_cv"]))
        for src, m in r["C_single_source"].items():
            lines.append(_row(f"C. Satu sumber saja ({src}), CV per pasien", m))
        for src, m in r["D_cross_source"].items():
            lines.append(_row(f"D. Latih sumber lain → uji {src}", m))
        lines += ["", "**E. Probe sumber** (menebak sumber gambar di dalam kelas yang sama):", ""]
        for p in r["E_source_probe"]:
            d_txt = f", median abs(d) {p['median_abs_d']:.2f}" if "median_abs_d" in p else ""
            lines.append(f"- {p['class']}: `{p['sources'][0]}` vs `{p['sources'][1]}` "
                         f"(n={p['n']}) → akurasi {p['accuracy']:.1%}, AUC {p['roc_auc']:.3f}"
                         + d_txt)
        if r.get("A_per_source"):
            lines += ["", "Akurasi per sumber pada valid (protokol A):", "",
                      "| Sumber | Kelas | n | Akurasi |", "|---|---|---|---|"]
            lines += [f"| {x['source']} | {x['class_name']} | {x['n']} | {x['accuracy']:.1%} |"
                      for x in r["A_per_source"]]
        lines.append("")
    first = next(iter(results.values()))
    lines += ["## Komposisi sumber (setelah dedup)", "", "| Sumber | " +
              " | ".join(next(iter(first["source_composition"].values())).keys()) + " |",
              "|---|" + "---|" * len(next(iter(first["source_composition"].values())))]
    for src, row in first["source_composition"].items():
        lines.append(f"| {src} | " + " | ".join(str(v) for v in row.values()) + " |")
    return "\n".join(lines) + "\n"


def bias_report(exp_dirs: list[str | Path], metadata_csv: str | Path | None = None,
                output_dir: str | Path = "artifacts/bias", seed: int = 42) -> dict:
    metadata = pd.read_csv(metadata_csv) if metadata_csv else None
    results = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for exp_dir in exp_dirs:
            df, feats, model_cfg, name = load_experiment(exp_dir)
            results[name] = run_protocols(annotate(df, metadata), feats, model_cfg, seed)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bias_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    report = render(results)
    (out / "bias_report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Tersimpan di: {out}")
    return results
