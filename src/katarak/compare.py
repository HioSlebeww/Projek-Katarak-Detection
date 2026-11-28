"""Perbandingan model + tuning hyperparameter yang jujur (nested CV per pasien).

Bekerja dari `features_*.csv` hasil `katarak train` (train + valid saja; test set tetap terkunci),
sehingga bisa dijalankan tanpa membaca gambar lagi.

Untuk setiap kandidat model:
  B. nested CV  — outer: StratifiedGroupKFold per pasien (estimasi performa);
                  inner: GridSearchCV per pasien (pemilihan hyperparameter). Tuning tidak pernah
                  melihat fold yang sedang dinilai -> tidak ada optimistic bias dari tuning.
  D. lintas sumber — tuning + latih di sumber lain, uji di sumber campuran (mis. ODIR).
Interval kepercayaan 95% dihitung dengan bootstrap per pasien.

Aturan pemilihan: skor = min(balanced accuracy B, balanced accuracy D) — model harus bagus di data
campuran DAN tetap bagus saat bertemu sumber baru. Model INCUMBENT (Random Forest dari skripsi)
dipertahankan kecuali ada penantang yang skornya lebih tinggi > `tolerance` (selisih yang lebih
kecil berada di bawah resolusi CI, jadi bukan alasan kuat untuk mengganti model).
Karena D ikut dipakai untuk memilih, angka D model terpilih sedikit optimistis;
estimasi akhir yang jujur = test set terkunci.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from .bias import annotate, load_experiment
from .config import ModelConfig
from .metrics import bootstrap_ci, compute_metrics
from .models import build_model

# Kandidat: (params tetap, grid yang di-tune, perlu scaling)
CANDIDATES: dict[str, tuple[dict, dict, bool]] = {
    "logistic_regression": (
        {"max_iter": 5000}, {"C": [0.01, 0.1, 1.0, 10.0]}, True),
    "svm": (
        {"kernel": "rbf"}, {"estimator__C": [0.3, 1.0, 3.0, 10.0],
                            "estimator__gamma": ["scale", 0.01]}, True),
    "knn": (
        {}, {"n_neighbors": [5, 11, 21], "weights": ["uniform", "distance"]}, True),
    "random_forest": (
        {"n_estimators": 300, "n_jobs": -1},
        {"min_samples_leaf": [1, 2, 5], "max_features": ["sqrt", 0.5]}, False),
    "extra_trees": (
        {"n_estimators": 300, "n_jobs": -1},
        {"min_samples_leaf": [1, 2, 5], "max_features": ["sqrt", 0.5]}, False),
    "hist_gradient_boosting": (
        {"max_iter": 300, "early_stopping": False},
        {"learning_rate": [0.03, 0.1], "max_leaf_nodes": [7, 15],
         "l2_regularization": [0.0, 1.0]}, False),
}

INCUMBENT = "random_forest"  # model skripsi; diganti hanya jika kalah secara bermakna
QUICK_GRID_LIMIT = 2  # --quick: ambil 2 nilai pertama tiap hyperparameter


def _pipeline(name: str, seed: int, quick: bool = False) -> tuple:
    fixed, grid, scale = CANDIDATES[name]
    params = dict(fixed)
    if name not in {"knn", "svm"}:
        params["random_state"] = seed
    pipe = build_model(ModelConfig(name=name, params=params, scale=scale))
    if quick:
        grid = {k: v[:QUICK_GRID_LIMIT] for k, v in grid.items()}
    return pipe, {f"clf__{k}": v for k, v in grid.items()}


def _search(pipe, grid: dict, seed: int, inner_folds: int) -> GridSearchCV:
    inner = StratifiedGroupKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
    return GridSearchCV(pipe, grid, cv=inner, scoring="roc_auc", n_jobs=-1, refit=True)


def _metrics(y: np.ndarray, score: np.ndarray) -> dict:
    pred = (score >= 0.5).astype(int)
    m = compute_metrics(y, pred, score)
    m["balanced_accuracy"] = float(balanced_accuracy_score(y, pred))
    return m


def nested_cv(pipe, grid: dict, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
              seed: int, outer_folds: int = 5, inner_folds: int = 3) -> tuple[np.ndarray, dict]:
    outer = StratifiedGroupKFold(n_splits=outer_folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    fold_auc, chosen = [], []
    for tr, te in outer.split(X, y, groups):
        gs = _search(clone(pipe), grid, seed, inner_folds)
        gs.fit(X.iloc[tr], y[tr], groups=groups[tr])
        oof[te] = gs.predict_proba(X.iloc[te])[:, 1]
        fold_auc.append(roc_auc_score(y[te], oof[te]))
        chosen.append({k.removeprefix("clf__"): v for k, v in gs.best_params_.items()})
    return oof, {"fold_auc_mean": float(np.mean(fold_auc)),
                 "fold_auc_std": float(np.std(fold_auc)), "chosen_params": chosen}


def compare_models(df: pd.DataFrame, feats: list[str], models: list[str] | None = None,
                   seed: int = 42, quick: bool = False, n_boot: int = 1000,
                   min_per_class: int = 30, tolerance: float = 0.01) -> dict:
    """df: hasil `annotate` (kolom source, group, dup_key). Test split diabaikan."""
    df = df[df["split"] != "test"].drop_duplicates("dup_key").reset_index(drop=True)
    X, y, groups = df[feats], df["label"].to_numpy(), df["group"].to_numpy()
    comp = pd.crosstab(df["source"], df["label"])
    mixed = [s for s, r in comp.iterrows() if (r >= min_per_class).all()]
    holdout = mixed[0] if mixed else None
    folds = 3 if quick else 5

    results: dict = {"n": int(len(df)), "holdout_source": holdout, "models": {}}
    for name in models or list(CANDIDATES):
        pipe, grid = _pipeline(name, seed, quick)
        oof, info = nested_cv(pipe, grid, X, y, groups, seed, outer_folds=folds)
        res = {"B_nested_cv": _metrics(y, oof) | info,
               "B_ci95": bootstrap_ci(y, oof, groups, n_boot, seed)}
        if holdout is not None:
            te = (df["source"] == holdout).to_numpy()
            gs = _search(clone(pipe), grid, seed, 3)
            gs.fit(X[~te], y[~te], groups=groups[~te])
            score = gs.predict_proba(X[te])[:, 1]
            res["D_cross_source"] = _metrics(y[te], score)
            res["D_ci95"] = bootstrap_ci(y[te], score, groups[te], n_boot, seed)
        final = _search(clone(pipe), grid, seed, folds).fit(X, y, groups=groups)
        res["final_params"] = {k.removeprefix("clf__"): _py(v)
                               for k, v in final.best_params_.items()}
        res["inner_cv_auc"] = float(final.best_score_)
        b = res["B_nested_cv"]["balanced_accuracy"]
        d = res.get("D_cross_source", {}).get("balanced_accuracy", b)
        res["selection_score"] = float(min(b, d))
        results["models"][name] = res
        print(f"  {name:<24} B bal.acc={b:.3f}  D bal.acc={d:.3f}")
    results["best_model"] = select_model(results["models"], tolerance)
    results["tolerance"] = tolerance
    return results


def select_model(models: dict[str, dict], tolerance: float = 0.01,
                 incumbent: str = INCUMBENT) -> str:
    best = max(models, key=lambda k: models[k]["selection_score"])
    if incumbent in models and \
            models[incumbent]["selection_score"] >= models[best]["selection_score"] - tolerance:
        return incumbent
    return best


def _py(v):
    return v.item() if hasattr(v, "item") else v


def best_model_config(results: dict) -> dict:
    """Bagian `model:` untuk config final (params tetap + hasil tuning)."""
    name = results["best_model"]
    fixed, _, scale = CANDIDATES[name]
    params = dict(fixed) | {k.removeprefix("estimator__"): v
                            for k, v in results["models"][name]["final_params"].items()}
    if name not in {"knn", "svm"}:
        params["random_state"] = 42
    return {"name": name, "params": params, "scale": scale}


def _fmt_ci(m: dict, ci: dict, key: str) -> str:
    lo, hi = ci.get(key, [np.nan, np.nan])
    return f"{m[key]:.1%} [{lo:.1%}–{hi:.1%}]"


def render(results: dict, exp_name: str) -> str:
    hold = results["holdout_source"]
    lines = [
        f"# Perbandingan Model — `{exp_name}`", "",
        f"n = {results['n']} gambar (train+valid, dedup; test set **tidak** dipakai). "
        "Semua angka = prediksi out-of-fold dari **nested CV per pasien** "
        "(hyperparameter dipilih di inner CV). Kurung = CI 95% bootstrap per pasien.", "",
        f"| Model | B. bal. acc | B. sensitivity | B. ROC-AUC (fold ± sd) "
        f"| D. → {hold}: bal. acc | D. sensitivity | Skor pilih ↑ |",
        "|---|---|---|---|---|---|---|",
    ]
    ranked = sorted(results["models"].items(), key=lambda kv: -kv[1]["selection_score"])
    for name, r in ranked:
        b, bci = r["B_nested_cv"], r["B_ci95"]
        d, dci = r.get("D_cross_source"), r.get("D_ci95", {})
        mark = " ⭐" if name == results["best_model"] else ""
        mark += " (skripsi)" if name == INCUMBENT else ""
        lines.append(
            f"| `{name}`{mark} | {_fmt_ci(b, bci, 'balanced_accuracy')} "
            f"| {_fmt_ci(b, bci, 'recall_sensitivity')} "
            f"| {b['roc_auc']:.3f} ({b['fold_auc_mean']:.3f} ± {b['fold_auc_std']:.3f}) "
            f"| {_fmt_ci(d, dci, 'balanced_accuracy') if d else '–'} "
            f"| {_fmt_ci(d, dci, 'recall_sensitivity') if d else '–'} "
            f"| {r['selection_score']:.3f} |")
    best = results["best_model"]
    lines += [
        "", "Skor pilih = min(bal. acc B, bal. acc D): model harus bagus di data campuran "
        "**dan** saat bertemu sumber baru. Model skripsi (`random_forest`) dipertahankan kecuali "
        f"ada penantang yang unggul > {results['tolerance']:.0%} poin (selisih lebih kecil "
        "berada di bawah resolusi CI).", "",
        f"**Model terpilih: `{best}`** dengan hyperparameter "
        f"`{results['models'][best]['final_params']}` (inner CV AUC "
        f"{results['models'][best]['inner_cv_auc']:.3f}).", "",
        "> Catatan: D ikut dipakai untuk memilih, jadi angka D model terpilih sedikit optimistis. "
        "Estimasi akhir yang jujur = evaluasi **satu kali** di test set terkunci.", "",
    ]
    return "\n".join(lines)


def compare_report(exp_dir: str | Path, output_dir: str | Path | None = None,
                   models: list[str] | None = None, metadata_csv: str | Path | None = None,
                   seed: int = 42, quick: bool = False, n_boot: int = 1000) -> dict:
    df, feats, _, name = load_experiment(exp_dir)
    metadata = pd.read_csv(metadata_csv) if metadata_csv else None
    print(f"Membandingkan model pada fitur `{name}` ({len(feats)} fitur)...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = compare_models(annotate(df, metadata), feats, models, seed, quick, n_boot)
    out = Path(output_dir or Path(exp_dir) / "compare")
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(results, indent=2, default=_py),
                                         encoding="utf-8")
    report = render(results, name)
    (out / "comparison.md").write_text(report, encoding="utf-8")
    (out / "best_model.yaml").write_text(
        yaml.safe_dump({"model": best_model_config(results)}, sort_keys=False),
        encoding="utf-8")
    print(report)
    print(f"Tersimpan di: {out}")
    return results
