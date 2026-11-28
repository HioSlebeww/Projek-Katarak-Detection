import numpy as np

from katarak.config import PreprocessingConfig
from katarak.preprocessing import crop_fundus, preprocess, read_image


def test_crop_fundus_removes_black_border():
    img = np.zeros((100, 120, 3), np.uint8)
    img[20:80, 30:90] = 150
    assert crop_fundus(img).shape == (60, 60, 3)


def test_crop_fundus_all_black_returns_input():
    img = np.zeros((10, 10, 3), np.uint8)
    assert crop_fundus(img).shape == img.shape


def test_preprocess_output_shape_and_dtype():
    img = np.random.default_rng(0).integers(0, 256, (90, 70, 3), dtype=np.uint8)
    out = preprocess(img, PreprocessingConfig(image_size=64, crop_fundus=True, clahe=True))
    assert out.shape == (64, 64) and out.dtype == np.uint8


def test_read_image_invalid_returns_none(tmp_path):
    bad = tmp_path / "x.jpg"
    bad.write_bytes(b"bukan gambar")
    assert read_image(bad) is None
    assert read_image(tmp_path / "tidak_ada.jpg") is None


def _disc(size=200, r=90, notch=False, clip=0):
    import cv2

    img = np.zeros((size, size, 3), np.uint8)
    c = size // 2
    cv2.circle(img, (c, c), r, (60, 90, 160), -1)
    if notch:  # tonjolan kecil di kanan atas, seperti penanda masker kamera
        a = np.deg2rad(-45)
        x, y = int(c + (r + 4) * np.cos(a)), int(c + (r + 4) * np.sin(a))
        cv2.rectangle(img, (x - 4, y - 4), (x + 4, y + 4), (60, 90, 160), -1)
    if clip:
        img[:clip] = 0
        img[-clip:] = 0
    return img


def test_circle_mask_removes_notch_keeps_clipped_retina():
    from katarak.preprocessing import apply_circle_mask

    notched = crop_fundus(_disc(notch=True))
    masked = apply_circle_mask(notched, 0.97)
    h, w = masked.shape[:2]
    assert notched[: h // 5, -w // 5 :].max() > 0  # notch ada sebelum masker
    clean = apply_circle_mask(crop_fundus(_disc()), 0.97)
    # Setelah masker, sudut kanan atas identik dengan fundus tanpa notch.
    hh, ww = min(h, clean.shape[0]), min(w, clean.shape[1])
    assert masked[: hh // 5, ww - ww // 5 : ww].max() == clean[: hh // 5, ww - ww // 5 : ww].max()

    # Fundus terpotong atas/bawah: masker tidak boleh memangkas sisi kiri/kanan retina.
    clipped = crop_fundus(_disc(clip=40))
    assert clipped.shape[1] > clipped.shape[0]
    out = apply_circle_mask(clipped, 0.97)
    mid = out.shape[0] // 2
    assert out[mid, 3].max() > 0 and out[mid, -4].max() > 0


def test_rim_notch_score_detects_notch_not_clipping():
    from katarak.preprocessing import rim_notch_score

    plain = rim_notch_score(crop_fundus(_disc()))
    notched = rim_notch_score(crop_fundus(_disc(notch=True)))
    clipped = rim_notch_score(crop_fundus(_disc(clip=40)))
    assert plain < 0.02
    assert notched > 0.05
    assert clipped < notched


def test_rim_audit_flags_class_correlated_notch(tmp_path):
    import cv2
    import pandas as pd

    from katarak.cli import main

    rows = []
    for i in range(12):
        label = i % 2  # semua katarak punya notch -> shortcut sempurna
        rel = f"img_{i}.png"
        cv2.imwrite(str(tmp_path / rel), _disc(notch=bool(label)))
        rows.append({"relpath": rel, "label": label,
                     "class_name": ["normal", "cataract"][label],
                     "source": "odir", "split": ["train", "valid", "test"][i % 3]})
    pd.DataFrame(rows).to_csv(tmp_path / "m.csv", index=False)
    out = tmp_path / "rim"
    main(["rim-audit", "-m", str(tmp_path / "m.csv"), "--data-root", str(tmp_path),
          "-o", str(out)])
    import json

    s = json.loads((out / "rim_notch.json").read_text())
    assert s["n"] == 8  # test terkunci tidak dibaca
    assert s["notch_rate_by_class"] == {"cataract": 1.0, "normal": 0.0}
    assert s["label_auc_within_odir"] == 1.0
