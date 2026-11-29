"""Buat grafik ringkasan README dari laporan JSON di ``reports/`` (tanpa foto pasien).

Semua angka dibaca dari file laporan hasil run asli, sehingga grafik bisa dibuat ulang dan
selalu konsisten dengan laporan::

    python scripts/make_figures.py                 # -> docs/assets/*.png
    python scripts/make_figures.py --out /tmp/fig  # folder lain

Grafik hanya memakai angka agregat, tanpa gambar dataset (lisensi dataset belum jelas).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "2026-11-28"

C_GLCM = "#98a2b3"
C_GLCM_FIX = "#6172f3"
C_CNN = "#7c3aed"
C_BAD = "#f04438"
C_OK = "#12b76a"


def _load(rel: str) -> dict:
    return json.loads((REPORTS / rel).read_text())


def exact_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Interval Clopper-Pearson (exact) tanpa scipy, lewat bisection pada CDF binomial."""

    def cdf(x: int, p: float) -> float:
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(x + 1))

    def bisect(f, target: float, increasing: bool) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if (f(mid) < target) == increasing:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    # batas bawah: P(X >= k | p) = alpha/2 (naik terhadap p); atas: P(X <= k | p) = alpha/2 (turun)
    lower = 0.0 if k == 0 else bisect(lambda p: 1 - cdf(k - 1, p), alpha / 2, increasing=True)
    upper = 1.0 if k == n else bisect(lambda p: cdf(k, p), alpha / 2, increasing=False)
    return lower, upper


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)


def fig_cross_source(out: Path) -> Path:
    """Protokol D: latih tanpa sumber ODIR, uji pada ODIR (sumber yang belum pernah dilihat)."""
    v1 = _load("bias_report.json")
    v2 = _load("v2/bias_report.json")
    raw = _load("v3/v3_cnn_raw/protocols.json")
    masked = _load("v3_final/v3_cnn_masked/protocols.json")
    rows = [
        ("Skripsi: GLCM 4 fitur + RF", v1["baseline_glcm_rf"], C_GLCM),
        ("GLCM 42 fitur + RF", v1["glcm_rf_improved"], C_GLCM),
        ("v2: split per pasien +\nharmonisasi (GLCM + RF)", v2["v2_harmonized_noblur"], C_GLCM_FIX),
        ("CNN EfficientNet-B0", raw, C_CNN),
        ("CNN + masker lingkaran\n(model final)", masked, C_CNN),
    ]
    labels = [r[0] for r in rows]
    sens = [r[1]["D_cross_source"]["odir"]["recall_sensitivity"] * 100 for r in rows]
    acc = [r[1]["D_cross_source"]["odir"]["accuracy"] * 100 for r in rows]

    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=110)
    y = list(range(len(rows)))[::-1]
    h = 0.38
    ax.barh([v + h / 2 for v in y], sens, h, color=[r[2] for r in rows], label="Sensitivity")
    ax.barh([v - h / 2 for v in y], acc, h, color=[r[2] for r in rows], alpha=0.4, label="Akurasi")
    for yi, s, a in zip(y, sens, acc, strict=True):
        ax.text(s + 0.4, yi + h / 2, f"{s:.1f}%", va="center", fontsize=9, fontweight="bold")
        ax.text(a + 0.4, yi - h / 2, f"{a:.1f}%", va="center", fontsize=8, color="#475467")
    ax.set_yticks(y, labels, fontsize=9)
    ax.set_xlim(60, 104)
    ax.set_xlabel("% pada sumber yang tidak pernah dilihat saat training (ODIR, n = 334–390)")
    ax.axvline(100, color="#d0d5dd", lw=0.8)
    ax.text(sens[0] + 6.5, y[0] + h / 2, "← 1 dari 4 katarak terlewat", va="center",
            fontsize=9, color=C_BAD, fontweight="bold")
    ax.set_title(
        "Generalisasi lintas sumber (protokol D): batang pekat = sensitivity, pudar = akurasi",
        fontsize=10.5,
        loc="left",
    )
    _style(ax)
    fig.tight_layout()
    path = out / "fig_cross_source.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _cm(ax, cm: dict, title: str, color: str) -> None:
    grid = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    for i in range(2):
        for j in range(2):
            ok = i == j
            val = grid[i][j]
            face = color if ok else (C_BAD if val else "#f2f4f7")
            ax.add_patch(
                plt.Rectangle((j, 1 - i), 1, 1, color=face, alpha=0.9 if ok or val else 1, lw=2,
                              ec="white")
            )
            ax.text(j + 0.5, 1.5 - i, str(val), ha="center", va="center", fontsize=20,
                    fontweight="bold", color="white" if ok or val else "#98a2b3")
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5], ["normal", "katarak"])
    ax.set_yticks([1.5, 0.5], ["normal", "katarak"])
    ax.set_xlabel("prediksi")
    ax.set_ylabel("label")
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_aspect("equal")
    _style(ax)
    ax.spines[["left", "bottom"]].set_visible(False)


def fig_locked_test(out: Path) -> Path:
    glcm = _load("v2_final/metrics.json")["test"]
    cnn = _load("v3_final/v3_cnn_masked/metrics_test.json")
    g_cm, c_cm = glcm["confusion_matrix"], cnn["confusion_matrix"]
    n = sum(c_cm.values())
    g_k, c_k = g_cm["tn"] + g_cm["tp"], c_cm["tn"] + c_cm["tp"]
    g_lo, g_hi = exact_ci(g_k, n)
    c_lo, c_hi = exact_ci(c_k, n)

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.3), dpi=110)
    _cm(axes[0], g_cm, f"GLCM + RF (v2_final)\nakurasi {g_k / n:.1%} · CI 95% exact "
        f"{g_lo:.1%}–{g_hi:.1%}", C_GLCM_FIX)
    _cm(axes[1], c_cm, f"CNN EfficientNet-B0 + masker\nakurasi {c_k / n:.0%} · CI 95% exact "
        f"≥ {c_lo:.1%}", C_CNN)
    fig.suptitle(
        f"Test set terkunci: {n} gambar dari pasien baru, dibuka satu kali di akhir.\n"
        "CNN memprediksi benar keenam error GLCM (McNemar exact p = 0,031). "
        "CI: Clopper-Pearson.",
        fontsize=9.5, x=0.02, ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    path = out / "fig_locked_test.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _by_class(gradcam: dict) -> dict[str, float]:
    tot: dict[str, list[float]] = {}
    for row in gradcam["per_source"]:
        t = tot.setdefault(row["class_name"], [0.0, 0.0])
        t[0] += row["cam_outside"] * row["n"]
        t[1] += row["n"]
    return {k: v[0] / v[1] for k, v in tot.items()}


def fig_shortcut(out: Path) -> Path:
    """Panel kiri: probe sumber (makin rendah makin baik). Kanan: notch tepi masker bukan kelas."""
    harm = _load("v3/v3_cnn_harmonized/protocols.json")
    masked = _load("v3_final/v3_cnn_masked/protocols.json")
    rim = _load("v3_final/audit/rim_notch.json")
    cam = _by_class(_load("v3_final/v3_cnn_masked/gradcam_test.json"))

    def probe(d: dict, key: str) -> float:
        return next(r["roc_auc"] for r in d[key] if r["class"] == "normal")

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0), dpi=110,
                             gridspec_kw={"width_ratios": [1.25, 1, 1]})

    ax = axes[0]
    # Ablation: satu-satunya beda v3_cnn_harmonized vs v3_cnn_masked adalah masker lingkaran.
    groups = [("embedding ImageNet\n(belum dilatih)", "E_probe_imagenet"),
              ("embedding\nsetelah fine-tune", "E_probe_finetuned")]
    width = 0.36
    for gi, (_label, key) in enumerate(groups):
        for j, (d, color, name) in enumerate(
            [(harm, C_GLCM_FIX, "tanpa masker"), (masked, C_CNN, "+ masker lingkaran")]
        ):
            v = probe(d, key)
            x = gi + (j - 0.5) * width
            ax.bar(x, v, width * 0.95, color=color, label=name if gi == 0 else None)
            ax.text(x, v + 0.006, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.legend(fontsize=8, loc="upper center", ncol=2, frameon=False, handlelength=1.2)
    ax.set_ylim(0.45, 1.1)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.axhline(0.5, color="#98a2b3", lw=1, ls="--")
    ax.set_ylabel("AUC menebak sumber dari embedding")
    ax.set_title(
        "Informasi sumber dalam fitur CNN\n(normal: EyePACS vs ODIR)\n"
        "makin rendah = makin sedikit shortcut\n(garis putus-putus = tebakan acak)",
        fontsize=9.5,
        loc="left",
    )
    _style(ax)

    ax = axes[1]
    rates = rim["notch_rate_by_class"]
    bars = ax.bar(["normal", "katarak"], [rates["normal"], rates["cataract"]],
                  color=[C_OK, C_BAD], width=0.55)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.0%}",
                ha="center", fontsize=9)
    ax.set_ylim(0, 0.6)
    ax.set_ylabel("proporsi gambar dengan notch")
    ax.set_title(
        f"Audit 'notch' tepi masker (n = {rim['n']})\n"
        f"AUC notch → kelas = {rim['label_auc_all']:.2f}\n"
        "(≈ acak: penanda sumber, bukan kelas)",
        fontsize=9.5,
        loc="left",
    )
    _style(ax)

    ax = axes[2]
    bars = ax.bar(["normal", "katarak"], [cam["normal"], cam["cataract"]],
                  color=[C_OK, C_BAD], width=0.55)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, f"{b.get_height():.3f}",
                ha="center", fontsize=9)
    ax.set_ylim(0, 0.45)
    ax.set_ylabel("porsi Grad-CAM di luar retina")
    ax.set_title(
        "Grad-CAM pada test (model final)\nkatarak: perhatian menyebar\n"
        "(bukti katarak = kabut global)",
        fontsize=9.5,
        loc="left",
    )
    _style(ax)

    fig.tight_layout()
    path = out / "fig_shortcut.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> list[Path]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "assets")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    paths = [fig_cross_source(args.out), fig_locked_test(args.out), fig_shortcut(args.out)]
    for p in paths:
        print(p)
    return paths


if __name__ == "__main__":
    main()
