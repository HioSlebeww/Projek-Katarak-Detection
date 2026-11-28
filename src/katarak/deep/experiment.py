"""Eksperimen CNN end-to-end: training, protokol bias C/D/E, dan laporan Grad-CAM.

Prinsip yang sama dengan Fase 2:
- split dari manifest v2 (per pasien), test set terkunci kecuali `--eval-test`;
- early stopping memakai potongan TRAIN per pasien, sehingga valid/test tidak memengaruhi training;
- protokol C (satu sumber), D (sumber baru), E (probe sumber pada embedding) dapat dibandingkan
  langsung dengan model GLCM.
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..bias import source_effect_size
from ..config import Config
from ..data import available_splits, load_split
from ..metrics import evaluate_split, format_ci, format_metrics, plot_confusion_matrix
from .data import FundusDataset, annotate, group_holdout, load_images, make_transforms
from .engine import device, embed, fit, predict, set_seed
from .gradcam import GradCAM, outside_fundus_ratio, overlay
from .models import CataractCNN, build_cnn

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- utilitas
def _out_dir(cfg: Config) -> Path:
    out = Path(cfg.output_dir) / cfg.experiment_name
    out.mkdir(parents=True, exist_ok=True)
    return out


def _cache_dir(cfg: Config) -> Path:
    return Path(cfg.output_dir) / "cache"


def prepare(cfg: Config, include_test: bool = False,
            splits: list[str] | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Muat split yang diminta. Piksel SEMUA split di-cache sekali (satu file per preprocessing),
    agar cnn-train / cnn-protocols / gradcam tidak membaca ulang dari Drive. Memuat piksel test ke
    cache bukan mengintip: test hanya dievaluasi jika diminta secara eksplisit."""
    splits = splits or available_splits(cfg.data, include_test=include_test)
    every = available_splits(cfg.data, include_test=True)
    df = pd.concat([load_split(cfg.data, s) for s in every], ignore_index=True)
    df, images = load_images(df, cfg.preprocessing, _cache_dir(cfg))
    keep = df["split"].isin(splits).to_numpy()
    return annotate(df[keep].reset_index(drop=True)), images[keep]


def _ds(cfg: Config, images: np.ndarray, labels: np.ndarray, augment: bool) -> FundusDataset:
    tf = make_transforms(cfg.preprocessing.image_size, augment and cfg.deep.augment)
    return FundusDataset(images, labels, tf)


def train_model(cfg: Config, images: np.ndarray, labels: np.ndarray, groups: np.ndarray,
                seed: int | None = None) -> tuple[CataractCNN, dict]:
    """Latih satu CNN; early stopping pada potongan per pasien dari data yang diberikan."""
    seed = cfg.seed if seed is None else seed
    set_seed(seed)
    fit_idx, stop_idx = group_holdout(labels, groups, cfg.deep.early_stop_frac, seed)
    model = build_cnn(cfg.deep.arch, cfg.deep.pretrained, cfg.deep.dropout)
    info = fit(model, _ds(cfg, images[fit_idx], labels[fit_idx], True),
               _ds(cfg, images[stop_idx], labels[stop_idx], False), cfg.deep, seed)
    return model, info


def save_model(model: CataractCNN, cfg: Config, path: Path, extra: dict | None = None) -> None:
    torch.save({"state_dict": model.state_dict(), "config": cfg.to_dict(),
                "class_names": cfg.data.classes, "threshold": 0.5, **(extra or {})}, path)


def load_model(path: str | Path, map_location: str | None = None) -> tuple[CataractCNN, Config]:
    bundle = torch.load(path, map_location=map_location or str(device()), weights_only=False)
    cfg = Config.from_dict(bundle["config"])
    model = build_cnn(cfg.deep.arch, pretrained=False, dropout=cfg.deep.dropout)
    model.load_state_dict(bundle["state_dict"])
    return model.to(map_location or device()).eval(), cfg


# --------------------------------------------------------------------------- training (A)
def cnn_train(cfg: Config, eval_test: bool = False) -> dict:
    out = _out_dir(cfg)
    include_test = eval_test or cfg.evaluation.report_test
    if not include_test:
        logger.info("Test set dikunci (pakai --eval-test hanya untuk evaluasi akhir).")
    df, images = prepare(cfg, include_test=include_test)
    y = df["label"].to_numpy()
    tr = (df["split"] == "train").to_numpy()
    model, info = train_model(cfg, images[tr], y[tr], df.loc[tr, "group"].to_numpy())
    metrics: dict = {"experiment": cfg.experiment_name, "arch": cfg.deep.arch,
                     "device": str(device()), "training": info}
    for split in df["split"].unique():
        if split == "train":
            continue
        m = (df["split"] == split).to_numpy()
        prob = predict(model, _ds(cfg, images[m], y[m], False), cfg.deep)
        pred = (prob >= 0.5).astype(int)
        sub = df[m]
        metrics[split] = evaluate_split(y[m], pred, prob, sub["path"], sub["class_name"], cfg.seed)
        plot_confusion_matrix(y[m], pred, cfg.data.classes, out / f"confusion_matrix_{split}.png",
                              f"{cfg.experiment_name} — {split}")
        sub[["path", "label", "class_name", "source"]].assign(
            predicted=pred, prob_cataract=prob, correct=pred == y[m]
        ).to_csv(out / f"predictions_{split}.csv", index=False)
    save_model(model, cfg, out / "model.pt")
    cfg.to_yaml(out / "config.yaml")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\n=== {cfg.experiment_name} ({cfg.deep.arch}, {device()}) ===")
    print(f"best epoch {info['best_epoch']} / {info['epochs_run']}")
    for split in ("valid", "test"):
        if split in metrics:
            print(f"[{split}]\n{format_metrics(metrics[split])}\n{format_ci(metrics[split])}")
    print(f"Artefak tersimpan di: {out}")
    return metrics


def cnn_evaluate(model_path: str | Path, split: str = "valid", data_root: str | None = None,
                 output_dir: str | Path | None = None) -> dict:
    """Evaluasi model.pt yang SUDAH dilatih pada satu split, tanpa melatih ulang.

    Dipakai untuk evaluasi test terkunci: model yang diuji identik dengan model yang dipilih di
    data dev (melatih ulang di GPU tidak deterministik). Threshold tetap dari bundle (0.5).
    """
    model, cfg = load_model(model_path)
    if data_root:
        cfg.data.root = data_root
    bundle = torch.load(model_path, map_location="cpu", weights_only=False)
    thr = float(bundle.get("threshold", 0.5))
    out = Path(output_dir or Path(model_path).parent)
    out.mkdir(parents=True, exist_ok=True)
    df, images = prepare(cfg, include_test=split == "test", splits=[split])
    y = df["label"].to_numpy()
    prob = predict(model, _ds(cfg, images, y, False), cfg.deep)
    pred = (prob >= thr).astype(int)
    metrics = evaluate_split(y, pred, prob, df["path"], df["class_name"], cfg.seed)
    metrics.update({"experiment": cfg.experiment_name, "split": split, "threshold": thr,
                    "model": str(model_path)})
    plot_confusion_matrix(y, pred, cfg.data.classes, out / f"confusion_matrix_{split}.png",
                          f"{cfg.experiment_name} — {split}")
    df[["path", "label", "class_name", "source"]].assign(
        predicted=pred, prob_cataract=prob, correct=pred == y
    ).to_csv(out / f"predictions_{split}.csv", index=False)
    (out / f"metrics_{split}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"=== {cfg.experiment_name} — {split} (n={len(y)}, threshold {thr}) ===")
    print(f"{format_metrics(metrics)}\n{format_ci(metrics)}")
    return metrics


# --------------------------------------------------------------------------- protokol C/D/E
def _summ(y: np.ndarray, prob: np.ndarray, paths, classes, seed: int) -> dict:
    m = evaluate_split(y, (prob >= 0.5).astype(int), prob, paths, classes, seed)
    m.pop("per_source", None)
    return m


def _probe(emb: np.ndarray, df: pd.DataFrame, seed: int, min_per_class: int = 30) -> list[dict]:
    """Probe sumber DI DALAM kelas: logistic regression di embedding, CV per pasien."""
    out = []
    for _, sub in df.groupby("label"):
        top = sub["source"].value_counts()
        top = top[top >= min_per_class].index[:2].tolist()
        if len(top) < 2:
            continue
        idx = sub.index[sub["source"].isin(top)].to_numpy()
        ys = (df.loc[idx, "source"] == top[0]).astype(int).to_numpy()
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            score = cross_val_predict(clf, emb[idx], ys, groups=df.loc[idx, "group"], cv=cv,
                                      method="predict_proba")[:, 1]
        out.append({"class": sub["class_name"].iloc[0], "sources": top, "n": int(len(idx)),
                    "roc_auc": float(roc_auc_score(ys, score)),
                    "median_abs_d": source_effect_size(emb[idx].astype(float), ys)})
    return out


def cnn_protocols(cfg: Config, protocols: list[str] | None = None, folds: int = 5,
                  min_per_class: int = 30) -> dict:
    """C: CV per pasien di sumber campuran · D: latih sumber lain -> uji sumber tsb ·
    E: probe sumber pada embedding (ImageNet saja vs setelah fine-tuning). Hanya train+valid."""
    protocols = [p.upper() for p in (protocols or ["C", "D", "E"])]
    out_dir = _out_dir(cfg)
    df, images = prepare(cfg, include_test=False)
    y, groups = df["label"].to_numpy(), df["group"].to_numpy()
    comp = pd.crosstab(df["source"], df["label"])
    mixed = [s for s, r in comp.iterrows() if (r >= min_per_class).all()]
    res: dict = {"experiment": cfg.experiment_name, "arch": cfg.deep.arch, "n": int(len(df)),
                 "mixed_sources": mixed, "C_single_source": {}, "D_cross_source": {}}

    for src in mixed:
        in_src = (df["source"] == src).to_numpy()
        idx = np.flatnonzero(in_src)
        if "C" in protocols:
            oof = np.zeros(len(idx))
            cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=cfg.seed)
            for k, (a, b) in enumerate(cv.split(idx, y[idx], groups[idx])):
                print(f"[C:{src}] fold {k + 1}/{folds}")
                model, _ = train_model(cfg, images[idx[a]], y[idx[a]], groups[idx[a]],
                                       cfg.seed + k)
                oof[b] = predict(model, _ds(cfg, images[idx[b]], y[idx[b]], False), cfg.deep)
            res["C_single_source"][src] = _summ(y[idx], oof, df["path"].iloc[idx],
                                                df["class_name"].iloc[idx], cfg.seed)
        if "D" in protocols:
            print(f"[D] latih tanpa {src} -> uji {src}")
            rest = np.flatnonzero(~in_src)
            model, _ = train_model(cfg, images[rest], y[rest], groups[rest])
            prob = predict(model, _ds(cfg, images[idx], y[idx], False), cfg.deep)
            res["D_cross_source"][src] = _summ(y[idx], prob, df["path"].iloc[idx],
                                               df["class_name"].iloc[idx], cfg.seed)

    if "E" in protocols:
        ds = _ds(cfg, images, y, False)
        frozen = build_cnn(cfg.deep.arch, cfg.deep.pretrained, cfg.deep.dropout).to(device())
        res["E_probe_imagenet"] = _probe(embed(frozen, ds, cfg.deep), df, cfg.seed)
        model_path = out_dir / "model.pt"
        if model_path.exists():
            tuned, _ = load_model(model_path)
            res["E_probe_finetuned"] = _probe(embed(tuned, ds, cfg.deep), df, cfg.seed)
        else:
            logger.warning("model.pt belum ada (jalankan cnn-train dulu); "
                           "probe fine-tuned dilewati")

    (out_dir / "protocols.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    report = render_protocols(res)
    (out_dir / "protocols.md").write_text(report, encoding="utf-8")
    print(report)
    return res


def _pct(m: dict | None, key: str) -> str:
    if not m:
        return "–"
    lo, hi = m.get("ci95", {}).get(key, [None, None])
    ci = f" [{lo:.1%}–{hi:.1%}]" if lo is not None else ""
    return f"{m[key]:.1%}{ci}"


def render_protocols(res: dict) -> str:
    lines = [f"# Protokol bias CNN — `{res['experiment']}` ({res['arch']})", "",
             f"n = {res['n']} (train+valid; test tidak dipakai). CI 95% = bootstrap per pasien.",
             "", "| Protokol | Akurasi | Sensitivity | Specificity | ROC-AUC |",
             "|---|---|---|---|---|"]
    for key, label in (("C_single_source", "C. Satu sumber ({s}), CV per pasien"),
                       ("D_cross_source", "D. Latih sumber lain → uji {s}")):
        for src, m in res.get(key, {}).items():
            lines.append(f"| {label.format(s=src)} | {_pct(m, 'accuracy')} "
                         f"| {_pct(m, 'recall_sensitivity')} | {_pct(m, 'specificity')} "
                         f"| {m['roc_auc']:.3f} |")
    for key, label in (("E_probe_imagenet", "ImageNet saja (tanpa fine-tuning)"),
                       ("E_probe_finetuned", "setelah fine-tuning")):
        if key in res:
            lines += ["", f"**E. Probe sumber pada embedding — {label}** (↓ lebih baik):", ""]
            lines += [f"- {p['class']}: `{p['sources'][0]}` vs `{p['sources'][1]}` (n={p['n']}) "
                      f"→ AUC {p['roc_auc']:.3f}, median abs(d) {p['median_abs_d']:.2f}"
                      for p in res[key]]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- Grad-CAM
def gradcam_report(model_path: str | Path, split: str = "valid", data_root: str | None = None,
                   output_dir: str | Path | None = None, n_per_group: int = 2,
                   batch_size: int = 16) -> dict:
    """Grad-CAM untuk satu split + metrik 'perhatian di luar retina' + galeri PNG.

    Galeri berisi foto dataset; jangan dipublikasikan sebelum lisensi dataset jelas.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model, cfg = load_model(model_path)
    if data_root:
        cfg.data.root = data_root
    out = Path(output_dir or Path(model_path).parent / "gradcam")
    out.mkdir(parents=True, exist_ok=True)
    df, images = prepare(cfg, splits=[split])
    y = df["label"].to_numpy()
    ds = _ds(cfg, images, y, False)
    cam_fn = GradCAM(model)
    cams, probs = [], []
    for i in range(0, len(ds), batch_size):
        x = torch.stack([ds[j][0] for j in range(i, min(i + batch_size, len(ds)))])
        c, p = cam_fn(x, target="predicted")
        cams.append(c)
        probs.append(p)
    cam_fn.remove()
    cams, probs = np.concatenate(cams), np.concatenate(probs)
    ratios = [outside_fundus_ratio(c, img) for c, img in zip(cams, images, strict=True)]
    df = df.assign(prob_cataract=probs, correct=(probs >= 0.5).astype(int) == y,
                   cam_outside=[r[0] for r in ratios], area_outside=[r[1] for r in ratios])
    df["cam_outside_excess"] = df["cam_outside"] / df["area_outside"].clip(lower=1e-3)
    df.drop(columns=["group"]).to_csv(out / f"gradcam_{split}.csv", index=False)

    by_src = (df.groupby(["source", "class_name"])
              .agg(n=("path", "size"), accuracy=("correct", "mean"),
                   cam_outside=("cam_outside", "mean"), area_outside=("area_outside", "mean"))
              .round(4).reset_index())
    summary = {
        "split": split, "n": int(len(df)),
        "cam_outside_mean": float(df["cam_outside"].mean()),
        "area_outside_mean": float(df["area_outside"].mean()),
        "cam_outside_errors": float(df.loc[~df["correct"], "cam_outside"].mean())
        if (~df["correct"]).any() else None,
        "per_source": by_src.to_dict(orient="records"),
    }
    (out / f"gradcam_{split}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def gallery(rows: pd.DataFrame, path: Path, title: str) -> None:
        if rows.empty:
            return
        n = len(rows)
        cols = min(4, n)
        nrows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(nrows, cols * 2, figsize=(cols * 4.2, nrows * 2.6 + 0.4))
        axes = np.atleast_2d(axes)
        for ax in axes.ravel():
            ax.axis("off")
        for k, (i, r) in enumerate(rows.iterrows()):
            ax_img, ax_cam = axes[k // cols, (k % cols) * 2], axes[k // cols, (k % cols) * 2 + 1]
            ax_img.imshow(images[i])
            ax_cam.imshow(overlay(images[i], cams[i]))
            mark = "✓" if r["correct"] else "✗"
            ax_img.set_title(f"{r['source']} · {r['class_name']}", fontsize=8)
            ax_cam.set_title(f"{mark} p={r['prob_cataract']:.2f} luar={r['cam_outside']:.0%}",
                             fontsize=8)
        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)

    picks = [g.sample(min(len(g), n_per_group), random_state=cfg.seed).index
             for _, g in df.groupby(["source", "class_name"])]
    samples = df.loc[np.concatenate(picks)] if picks else df.iloc[:0]
    gallery(samples, out / f"gradcam_{split}_samples.png",
            f"Grad-CAM {cfg.experiment_name} — {split}: contoh per sumber")
    gallery(df[~df["correct"]], out / f"gradcam_{split}_errors.png",
            f"Grad-CAM {cfg.experiment_name} — {split}: salah prediksi")

    print(f"Grad-CAM {split}: massa perhatian di luar retina {summary['cam_outside_mean']:.1%} "
          f"(luas area di luar retina {summary['area_outside_mean']:.1%})")
    print(by_src.to_string(index=False))
    print(f"Tersimpan di: {out}")
    return summary
