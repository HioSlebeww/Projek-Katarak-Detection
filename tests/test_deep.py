"""Uji logika Fase 3 (CNN) pada data sintetis kecil di CPU. Dilewati jika PyTorch tidak ada."""

import json

import cv2
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from conftest import make_fundus  # noqa: E402

from katarak.config import Config  # noqa: E402
from katarak.deep.gradcam import GradCAM, outside_fundus_ratio  # noqa: E402
from katarak.deep.models import build_cnn  # noqa: E402


@pytest.fixture(scope="module")
def manifest_dataset(tmp_path_factory):
    """Mirip v2: ODIR (2 kelas, ID pasien), EyePACS (normal), resolusi rendah (katarak)."""
    root = tmp_path_factory.mktemp("deep") / "raw"
    rng = np.random.default_rng(0)
    rows = []
    specs = [("odir", 0, 40, "{i}_left.jpg"), ("odir", 1, 40, "{i}_right.jpg"),
             ("eyepacs", 0, 36, "{i}_left.jpeg"), ("lowres", 1, 36, "_{i}_99.jpg")]
    for src, label, n, pattern in specs:
        cls = ["normal", "cataract"][label]
        d = root / "all" / cls
        d.mkdir(parents=True, exist_ok=True)
        for k in range(n):
            i = k + (0 if label == 0 else 1000) + (5000 if src == "eyepacs" else 0)
            name = pattern.format(i=i)
            cv2.imwrite(str(d / name), make_fundus(rng, 96, bool(label)))
            split = ["train"] * 6 + ["valid", "valid", "test", "test"]
            rows.append({"relpath": f"all/{cls}/{name}", "label": label, "class_name": cls,
                         "split": split[k % 10]})
    man = root.parent / "v2.csv"
    pd.DataFrame(rows).to_csv(man, index=False)
    return root, man


def _cfg(root, man, out) -> Config:
    return Config.from_dict({
        "experiment_name": "cnn_test", "seed": 0,
        "data": {"root": str(root), "manifest": str(man)},
        "preprocessing": {"image_size": 64, "crop_fundus": True, "harmonize_size": 64,
                          "jpeg_quality": 75},
        "deep": {"arch": "resnet18", "pretrained": False, "epochs": 2, "batch_size": 16,
                 "patience": 1, "num_workers": 0, "freeze_epochs": 0},
        "output_dir": str(out)})


def test_build_cnn_heads():
    for arch in ["resnet18", "mobilenet_v3_small", "efficientnet_b0"]:
        m = build_cnn(arch, pretrained=False).eval()
        x = torch.randn(2, 3, 64, 64)
        assert m(x).shape == (2,)
        assert m.embed(x).ndim == 2


def test_gradcam_and_outside_metric():
    m = build_cnn("resnet18", pretrained=False)
    cam_fn = GradCAM(m)
    cams, probs = cam_fn(torch.randn(3, 3, 64, 64))
    cam_fn.remove()
    assert cams.shape == (3, 64, 64) and probs.shape == (3,)
    assert cams.min() >= 0 and cams.max() <= 1 + 1e-6
    rgb = np.zeros((64, 64, 3), np.uint8)
    rgb[16:48, 16:48] = 120
    cam = np.zeros((64, 64))
    cam[:8, :8] = 1  # semua perhatian di pojok (luar retina)
    out_mass, out_area = outside_fundus_ratio(cam, rgb)
    assert out_mass == pytest.approx(1.0) and out_area == pytest.approx(0.75)


def test_cnn_end_to_end(manifest_dataset, tmp_path):
    from katarak.deep.experiment import cnn_protocols, cnn_train, gradcam_report

    root, man = manifest_dataset
    cfg = _cfg(root, man, tmp_path)
    metrics = cnn_train(cfg)
    assert "valid" in metrics and "test" not in metrics  # test terkunci
    assert {"ci95", "per_source"} <= set(metrics["valid"])
    exp = tmp_path / "cnn_test"
    assert (exp / "model.pt").exists() and (exp / "predictions_valid.csv").exists()

    res = cnn_protocols(cfg, ["C", "D", "E"], folds=2)
    assert res["mixed_sources"] == ["odir"]
    assert "odir" in res["C_single_source"] and "odir" in res["D_cross_source"]
    assert res["n"] == int((pd.read_csv(man)["split"] != "test").sum())
    assert len(res["E_probe_imagenet"]) == 2 and len(res["E_probe_finetuned"]) == 2
    assert json.loads((exp / "protocols.json").read_text())["arch"] == "resnet18"

    summary = gradcam_report(exp / "model.pt", "valid")
    assert 0 <= summary["cam_outside_mean"] <= 1
    assert (exp / "gradcam" / "gradcam_valid_samples.png").exists()

    # Evaluasi model tersimpan (tanpa latih ulang) harus sama persis dengan hasil cnn_train.
    from katarak.cli import main

    with pytest.raises(SystemExit):
        main(["cnn-evaluate", "-m", str(exp / "model.pt"), "--split", "test"])
    ev_dir = tmp_path / "ev"
    main(["cnn-evaluate", "-m", str(exp / "model.pt"), "--split", "valid",
          "--output-dir", str(ev_dir)])
    ev = json.loads((ev_dir / "metrics_valid.json").read_text())
    assert ev["accuracy"] == pytest.approx(metrics["valid"]["accuracy"])
    main(["cnn-evaluate", "-m", str(exp / "model.pt"), "--split", "test", "--eval-test",
          "--output-dir", str(ev_dir)])
    n_test = int((pd.read_csv(man)["split"] == "test").sum())
    assert json.loads((ev_dir / "metrics_test.json").read_text())["n_samples"] == n_test

    test_metrics = cnn_train(cfg, eval_test=True)
    assert "test" in test_metrics


def test_preprocess_rgb_applies_circle_mask():
    import numpy as np

    from katarak.config import PreprocessingConfig
    from katarak.deep.data import preprocess_rgb

    img = np.full((120, 120, 3), 200, np.uint8)  # persegi penuh: sudut terang
    plain = preprocess_rgb(img, PreprocessingConfig(image_size=64, crop_fundus=True))
    masked = preprocess_rgb(img, PreprocessingConfig(image_size=64, crop_fundus=True,
                                                     circle_mask=0.95))
    assert plain[0, 0].min() > 150 and masked[0, 0].max() == 0
    assert masked[32, 32].min() > 150
