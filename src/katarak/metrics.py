"""Metrik evaluasi klasifikasi biner (kelas positif = 1 = katarak)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None = None
) -> dict:
    """Akurasi, presisi, recall/sensitivity, specificity, F1, ROC-AUC, confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    metrics = {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": None,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
    if y_score is not None and len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
    return metrics


def format_metrics(m: dict) -> str:
    cm = m["confusion_matrix"]
    auc = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "-"
    return (
        f"  n={m['n_samples']}  akurasi={m['accuracy']:.2%}  presisi={m['precision']:.2%}  "
        f"sensitivity={m['recall_sensitivity']:.2%}  specificity={m['specificity']:.2%}  "
        f"F1={m['f1']:.2%}  ROC-AUC={auc}\n"
        f"  confusion matrix: TN={cm['tn']} FP={cm['fp']} FN={cm['fn']} TP={cm['tp']}"
    )


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str], path: str | Path, title: str
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def bootstrap_ci(y: np.ndarray, score: np.ndarray, groups: np.ndarray, n_boot: int = 1000,
                 seed: int = 0) -> dict:
    """CI 95% per pasien (resample pasien, bukan gambar) untuk metrik utama."""
    rng = np.random.default_rng(seed)
    y, score, groups = np.asarray(y), np.asarray(score), np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    keys = ("accuracy", "balanced_accuracy", "recall_sensitivity", "specificity", "roc_auc")
    vals: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
        yb, sb = y[idx], score[idx]
        if len(np.unique(yb)) < 2:
            continue
        pred = (sb >= 0.5).astype(int)
        tp = ((pred == 1) & (yb == 1)).sum()
        tn = ((pred == 0) & (yb == 0)).sum()
        sens, spec = tp / (yb == 1).sum(), tn / (yb == 0).sum()
        vals["accuracy"].append((pred == yb).mean())
        vals["balanced_accuracy"].append((sens + spec) / 2)
        vals["recall_sensitivity"].append(sens)
        vals["specificity"].append(spec)
        vals["roc_auc"].append(roc_auc_score(yb, sb))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            for k, v in vals.items() if v}


def format_ci(m: dict) -> str:
    ci = m.get("ci95")
    if not ci:
        return ""
    names = {"accuracy": "akurasi", "recall_sensitivity": "sensitivity",
             "specificity": "specificity", "roc_auc": "ROC-AUC"}
    return "  CI 95% (bootstrap per pasien): " + "  ".join(
        f"{names[k]}=[{ci[k][0]:.3f}, {ci[k][1]:.3f}]" for k in names if k in ci)


def evaluate_split(y: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None,
                   paths, class_names, seed: int = 42) -> dict:
    """Metrik + CI 95% bootstrap per pasien + akurasi per sumber untuk satu split evaluasi."""
    import pandas as pd

    from .sources import infer_source, patient_group

    y, y_pred = np.asarray(y), np.asarray(y_pred)
    m = compute_metrics(y, y_pred, y_score)
    if y_score is not None and len(np.unique(y)) == 2:
        groups = np.array([patient_group(p) for p in paths])
        m["ci95"] = bootstrap_ci(y, np.asarray(y_score), groups, seed=seed)
    m["per_source"] = (
        pd.DataFrame({"source": [infer_source(p) for p in paths],
                      "class_name": list(class_names), "correct": y_pred == y})
        .groupby(["source", "class_name"])["correct"].agg(["size", "mean"])
        .rename(columns={"size": "n", "mean": "accuracy"}).round(4)
        .reset_index().to_dict(orient="records"))
    return m
