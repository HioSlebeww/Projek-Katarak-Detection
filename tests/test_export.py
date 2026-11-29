"""Ekspor ONNX untuk demo browser: prob & CAM di dalam graph harus sama dengan PyTorch/Grad-CAM."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
ort = pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")


def _save(tmp_path, arch):
    from katarak.config import Config
    from katarak.deep.experiment import save_model
    from katarak.deep.models import build_cnn

    cfg = Config.from_dict({
        "experiment_name": f"export_{arch}",
        "preprocessing": {"image_size": 96, "crop_fundus": True, "circle_mask": 0.95,
                          "harmonize_size": 96, "jpeg_quality": 75},
        "deep": {"arch": arch, "pretrained": False},
    })
    torch.manual_seed(0)
    model = build_cnn(arch, pretrained=False)
    # Model acak murni menghasilkan logit konstan & CAM nol (normalisasi CAM jadi noise).
    # Kalibrasi statistik BatchNorm pada data acak agar aktivasinya bervariasi seperti model nyata.
    model.train()
    with torch.no_grad():
        for _ in range(3):
            model(torch.randn(8, 3, 96, 96))
    model.eval()
    path = tmp_path / f"{arch}.pt"
    save_model(model, cfg, path)
    return path


def test_export_matches_torch_and_gradcam(tmp_path):
    from katarak.benchmark import synthetic_fundus
    from katarak.deep.export import export_onnx
    from katarak.deep.predictor import CNNPredictor

    path = _save(tmp_path, "efficientnet_b0")
    meta = export_onnx(path, tmp_path / "web", n_check=3)
    assert meta["parity"]["max_abs_prob_diff"] < 1e-4
    assert meta["parity"]["max_abs_cam_diff_vs_gradcam"] < 1e-3
    saved = json.loads((tmp_path / "web" / "model.json").read_text())
    assert saved["preprocessing"] == {"crop_fundus": True, "circle_mask": 0.95,
                                      "harmonize_size": 96, "jpeg_quality": 75, "image_size": 96}

    # Gambar nyata (sintetis) lewat jalur serving vs ONNX dengan tensor yang sama.
    pred = CNNPredictor(path)
    x, _ = pred._tensor(synthetic_fundus(300, seed=1))
    sess = ort.InferenceSession(str(tmp_path / "web" / "model.onnx"),
                                providers=["CPUExecutionProvider"])
    prob, cam = sess.run(None, {"input": x.numpy()})
    assert abs(float(prob[0]) - pred.predict(synthetic_fundus(300, seed=1))["prob_cataract"]) < 1e-4
    assert cam.shape == (1, 96, 96)
    assert 0 <= cam.min() and 0.99 < cam.max() <= 1 + 1e-6


def test_export_rejects_unsupported_backbone(tmp_path):
    from katarak.deep.export import export_onnx

    with pytest.raises(ValueError, match="EfficientNet"):
        export_onnx(_save(tmp_path, "resnet18"), tmp_path / "web")
