import json

import numpy as np
import pandas as pd
import pytest

from katarak.cli import main
from katarak.config import Config
from katarak.preprocessing import harmonize
from katarak.splits import make_splits, relative_path
from katarak.train import train


def _fake_index(n_patients: int = 60) -> pd.DataFrame:
    rows = []
    for i in range(n_patients):  # odir: 2 mata per pasien, kedua kelas
        cls = "cataract" if i % 2 else "normal"
        for eye in ("left", "right"):
            rows.append((f"train/{cls}/{i}_{eye}.jpg", cls, f"m{i}{eye}"))
    for i in range(80):
        rows.append((f"train/normal/{1000 + i}_left.jpeg", "normal", f"e{i}"))
        rows.append((f"valid/cataract/_1_{i}.jpg", "cataract", f"l{i}"))
    rows.append(("valid/cataract/Copy of _1_0.jpg", "cataract", "l0"))  # salinan
    rows.append(("train/normal/foto_aneh.png", "normal", "x1"))         # stratum kecil
    df = pd.DataFrame(rows, columns=["relpath", "class_name", "md5"])
    df["label"] = (df["class_name"] == "cataract").astype(int)
    return df


def test_make_splits_no_leakage_and_dedup():
    manifest, summary = make_splits(_fake_index(), test_size=0.15, val_size=0.15, seed=0)
    assert summary["n_duplicates_removed"] == 1
    assert not manifest["relpath"].str.startswith("valid/cataract/Copy of").any()
    assert summary["groups_in_multiple_splits"] == 0
    assert manifest.groupby("group")["split"].nunique().max() == 1
    sizes = manifest["split"].value_counts(normalize=True)
    assert sizes["test"] == pytest.approx(0.15, abs=0.05)
    assert sizes["valid"] == pytest.approx(0.15, abs=0.05)
    # setiap split punya kedua kelas & sumber odir
    for _, part in manifest.groupby("split"):
        assert set(part["class_name"]) == {"normal", "cataract"}
        assert "odir" in set(part["source"])
    json.dumps(summary)  # harus bisa diserialisasi


def test_make_splits_deterministic():
    a, _ = make_splits(_fake_index(), seed=1)
    b, _ = make_splits(_fake_index(), seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_relative_path():
    assert relative_path("/content/drive/MyDrive/datasets/train/normal/a.jpg",
                         "/content/drive/MyDrive/datasets") == "train/normal/a.jpg"
    assert relative_path("/x/y/train/normal/a.jpg") == "train/normal/a.jpg"


def test_harmonize_equalizes_resolution_and_reencodes():
    rng = np.random.default_rng(0)
    big = rng.integers(0, 256, (900, 800, 3), dtype=np.uint8)
    small = rng.integers(0, 256, (150, 150, 3), dtype=np.uint8)
    hb, hs = harmonize(big, 224, 75), harmonize(small, 224, 75)
    assert hb.shape == hs.shape == (224, 224, 3)
    assert not np.array_equal(harmonize(small, 224, None), hs)  # JPEG mengubah piksel
    blurred = harmonize(big, 224, None, blur_sigma=1.0)
    assert blurred.std() < harmonize(big, 224, None).std()  # blur meredam detail frekuensi tinggi


def test_source_effect_size():
    from katarak.bias import source_effect_size

    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    y = np.repeat([0, 1], 100)
    assert source_effect_size(X, y) < 0.3
    X[y == 1] += 2.0
    assert source_effect_size(X, y) > 1.5


def test_manifest_workflow(synthetic_dataset, tmp_path, capsys):
    cfg = Config.from_yaml("configs/v2_harmonized.yaml")
    cfg.data.root = str(synthetic_dataset)
    cfg.output_dir = str(tmp_path / "artifacts")
    cfg.evaluation.cv_folds = 3
    cfg.preprocessing.harmonize_size = 64
    cfg.preprocessing.image_size = 64
    src_cfg = tmp_path / "src.yaml"
    Config.from_yaml("configs/baseline_glcm_rf.yaml").to_yaml(src_cfg)

    manifest = tmp_path / "splits" / "v2.csv"
    main(["make-splits", "-c", str(src_cfg), "--data-root", str(synthetic_dataset),
          "-o", str(manifest), "--seed", "0"])
    assert "grup bocor antar split: 0" in capsys.readouterr().out
    cfg.data.manifest = str(manifest)

    metrics = train(cfg, n_jobs=1)
    assert {"train", "valid"} <= set(metrics) and "test" not in metrics  # test terkunci
    cfg.evaluation.report_test = True
    assert "test" in train(cfg, n_jobs=1)
