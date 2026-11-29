"""Pemeriksaan input sederhana: apakah gambar terlihat seperti foto fundus retina?

Model hanya pernah melihat foto fundus. Gambar lain (foto wajah, mata luar, dokumen) tetap akan
mendapat prediksi yang tampak yakin. Pemeriksaan heuristik ini TIDAK menolak gambar. Ia
mengembalikan peringatan agar demo/API tidak menyajikan hasil seperti itu tanpa keterangan.
Heuristik sengaja longgar (lebih baik sesekali tidak memperingatkan daripada sering salah alarm
pada foto fundus asli).
"""

from __future__ import annotations

import numpy as np

from .preprocessing import crop_fundus

MIN_SIDE = 128


def fundus_check(image_bgr: np.ndarray, threshold: int = 15) -> dict:
    """Return {"looks_like_fundus": bool, "warnings": [...], "stats": {...}}."""
    warnings: list[str] = []
    h, w = image_bgr.shape[:2]
    if min(h, w) < MIN_SIDE:
        warnings.append(f"Resolusi sangat kecil ({w}×{h} px); detail retina mungkin tidak cukup.")

    bright = image_bgr.max(axis=-1) > threshold
    dark_frac = float(1 - bright.mean())
    crop = crop_fundus(image_bgr, threshold=threshold)
    ch, cw = crop.shape[:2]
    aspect = min(ch, cw) / max(ch, cw)
    fill = float((crop.max(axis=-1) > threshold).mean())
    region = image_bgr[bright] if bright.any() else image_bgr.reshape(-1, 3)
    b, g, r = (float(v) for v in region.reshape(-1, 3).mean(axis=0))

    if dark_frac < 0.03 or fill > 0.97:
        warnings.append("Tidak tampak latar hitam/lingkaran khas foto fundus.")
    if aspect < 0.6:
        warnings.append("Area gambar sangat tidak persegi untuk foto fundus.")
    if r < b or r < g:
        warnings.append("Warna dominan tidak khas fundus (retina umumnya merah-oranye).")
    if bright.mean() < 0.15:
        warnings.append("Gambar sangat gelap.")

    return {
        "looks_like_fundus": not warnings,
        "warnings": warnings,
        "stats": {"dark_fraction": round(dark_frac, 3), "fill_ratio": round(fill, 3),
                  "aspect": round(aspect, 3), "mean_rgb": [round(r), round(g), round(b)]},
    }
