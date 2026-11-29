import numpy as np
import pandas as pd
import pytest

from katarak.bias import annotate, render, run_protocols
from katarak.config import ModelConfig
from katarak.sources import canonical_name, infer_source, is_copy, patient_group


@pytest.mark.parametrize("path,source", [
    ("/d/train/normal/10007_left.jpeg", "eyepacs"),
    ("/d/train/normal/1054_right.jpg", "odir"),
    ("/d/valid/cataract/Copy of 2203_right.jpg", "odir"),
    ("/d/train/cataract/_99_746342 (1).jpg", "lowres_cataract"),
    ("/d/train/cataract/img_0501.jpg", "img_series"),
    ("/d/train/cataract/cataract_083.jpg", "cataract_series"),
    ("/d/train/normal/foto.png", "other"),
])
def test_infer_source(path, source):
    assert infer_source(path) == source


def test_copies_and_patient_groups():
    assert canonical_name("x/Copy of img_0501.jpg") == "img_0501.jpg"
    assert canonical_name("x/_99_746342 (1).jpg") == "_99_746342.jpg"
    assert is_copy("x/Copy of a.jpg") and not is_copy("x/a.jpg")
    # mata kiri & kanan pasien sama -> grup sama; sumber berbeda -> grup berbeda
    assert patient_group("a/1102_left.jpg") == patient_group("b/1102_right.jpg") == "odir:1102"
    assert patient_group("a/1102_left.jpeg") != patient_group("a/1102_left.jpg")
    # salinan ikut grup aslinya
    assert patient_group("a/Copy of img_0501.jpg") == patient_group("a/img_0501.jpg")


def _confounded_features(seed: int = 0) -> pd.DataFrame:
    """Normal dari eyepacs+odir, katarak dari lowres+odir.
    f_signal = sinyal katarak (lemah), f_source = sidik jari sumber (kuat)."""
    rng = np.random.default_rng(seed)
    rows = []
    spec = [("eyepacs", "normal", 120, "{i}_left.jpeg"), ("odir", "normal", 60, "{i}_left.jpg"),
            ("odir", "cataract", 60, "{i}_right.jpg"),
            ("lowres_cataract", "cataract", 120, "_1_{i}.jpg")]
    offset = {"eyepacs": 3.0, "odir": 0.0, "lowres_cataract": -3.0}
    for src, cls, n, pattern in spec:
        label = int(cls == "cataract")
        for i in range(n):
            pid = i + (5000 if cls == "cataract" else 0)
            split = "valid" if i % 5 == 0 else "train"
            rows.append({
                "split": split, "path": f"/d/{split}/{cls}/{pattern.format(i=pid)}",
                "label": label, "class_name": cls,
                "f_signal": label * 0.8 + rng.normal(0, 1),
                "f_source": offset[src] + rng.normal(0, 0.3),
            })
    df = pd.DataFrame(rows)
    dup = df.iloc[[0]].copy()
    dup["path"] = dup["path"].str.replace("/d/train/normal/", "/d/train/normal/Copy of ")
    return pd.concat([df, dup], ignore_index=True)


def test_bias_protocols_detect_confounding():
    df = annotate(_confounded_features())
    cfg = ModelConfig(name="random_forest", params={"n_estimators": 50, "random_state": 0})
    r = run_protocols(df, ["f_signal", "f_source"], cfg, min_per_class=30)

    assert r["n_duplicates_removed"] == 1
    assert set(r["C_single_source"]) == {"odir"} and set(r["D_cross_source"]) == {"odir"}
    # data gabungan terlihat "bagus" karena sumber membocorkan kelas ...
    assert r["B_clean_group_cv"]["accuracy"] > r["C_single_source"]["odir"]["accuracy"]
    # ... dan fitur sangat mudah menebak sumber di dalam kelas yang sama
    assert all(p["roc_auc"] > 0.95 for p in r["E_source_probe"])
    assert "Probe sumber" in render({"exp": r})
