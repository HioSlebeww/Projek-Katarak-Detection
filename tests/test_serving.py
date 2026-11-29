"""Uji Fase 4: predictor CNN, cek input fundus, REST API, demo Gradio, model store, benchmark."""

import base64
import hashlib

import cv2
import numpy as np
import pytest

from katarak.benchmark import synthetic_fundus
from katarak.quality import fundus_check

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    from katarak.config import Config
    from katarak.deep.experiment import save_model
    from katarak.deep.models import build_cnn

    cfg = Config.from_dict({
        "experiment_name": "serve_test",
        "preprocessing": {"image_size": 64, "crop_fundus": True, "circle_mask": 0.95,
                          "harmonize_size": 64, "jpeg_quality": 75},
        "deep": {"arch": "resnet18", "pretrained": False},
    })
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("model") / "model.pt"
    save_model(build_cnn("resnet18", pretrained=False), cfg, path)
    return path


@pytest.fixture(scope="module")
def predictor(model_path):
    from katarak.deep.predictor import CNNPredictor

    return CNNPredictor(model_path)


def _jpeg(img: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", img)[1].tobytes()


# --------------------------------------------------------------------------- input check
def test_fundus_check_accepts_fundus_and_flags_others():
    assert fundus_check(synthetic_fundus(512))["looks_like_fundus"]
    # Foto "biasa": penuh tanpa latar hitam, dominan biru.
    photo = np.zeros((300, 400, 3), np.uint8)
    photo[:] = (200, 150, 90)
    res = fundus_check(photo)
    assert not res["looks_like_fundus"] and len(res["warnings"]) >= 2
    assert any("kecil" in w for w in fundus_check(synthetic_fundus(96))["warnings"])


# --------------------------------------------------------------------------- predictor
def test_predictor_predict_and_explain(predictor):
    img = synthetic_fundus(300)
    r = predictor.predict(img)
    assert r["label"] in ("normal", "cataract") and 0 <= r["prob_cataract"] <= 1
    assert sum(r["probabilities"].values()) == pytest.approx(1, abs=1e-5)
    assert r["input_check"]["looks_like_fundus"]
    r2, over, rgb = predictor.explain(img)
    assert over.shape == rgb.shape == (64, 64, 3) and over.dtype == np.uint8
    assert r2["prob_cataract"] == pytest.approx(r["prob_cataract"], abs=1e-4)
    info = predictor.info
    assert info["arch"] == "resnet18" and len(info["sha256"]) == 64


def test_predictor_matches_training_preprocessing(predictor, model_path):
    """Probabilitas demo == probabilitas jalur evaluasi (preprocess_rgb + transform + model)."""
    from katarak.deep.data import make_transforms, preprocess_rgb
    from katarak.deep.experiment import load_model

    model, cfg = load_model(model_path, map_location="cpu")
    img = synthetic_fundus(256, seed=3)
    x = make_transforms(64, False)(preprocess_rgb(img, cfg.preprocessing)).unsqueeze(0)
    with torch.no_grad():
        ref = torch.sigmoid(model(x)).item()
    assert predictor.predict(img)["prob_cataract"] == pytest.approx(ref, abs=1e-5)


# --------------------------------------------------------------------------- REST API
@pytest.fixture(scope="module")
def client(predictor):
    pytest.importorskip("fastapi")
    pytest.importorskip("multipart")
    from fastapi.testclient import TestClient

    from katarak.serving.api import create_app

    return TestClient(create_app(predictor=predictor, with_ui=False))


def test_api_health_model_predict(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/model").json()["arch"] == "resnet18"
    files = {"file": ("f.jpg", _jpeg(synthetic_fundus(256)), "image/jpeg")}
    r = client.post("/predict", files=files)
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in ("normal", "cataract") and "disclaimer" in body
    assert "gradcam_png_base64" not in body
    r = client.post("/predict?gradcam=true", files=files).json()
    png = base64.b64decode(r["gradcam_png_base64"])
    assert cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR).shape == (64, 64, 3)


def test_api_rejects_bad_input(client):
    assert client.post("/predict", files={"file": ("x.jpg", b"", "image/jpeg")}).status_code == 400
    bad = {"file": ("x.jpg", b"bukan gambar", "image/jpeg")}
    assert client.post("/predict", files=bad).status_code == 415
    assert client.post("/predict").status_code == 422


def test_api_health_503_without_model(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from katarak.serving import model_store
    from katarak.serving.api import create_app

    monkeypatch.delenv("KATARAK_MODEL_PATH", raising=False)
    monkeypatch.delenv("KATARAK_MODEL_URL", raising=False)
    monkeypatch.setattr(model_store, "DEFAULT_PATH", tmp_path / "tidak_ada.pt")
    assert TestClient(create_app(with_ui=False)).get("/health").status_code == 503


# --------------------------------------------------------------------------- Gradio
def test_gradio_demo_runs(predictor):
    gr = pytest.importorskip("gradio")
    from katarak.serving.ui import build_demo

    demo = build_demo(lambda: predictor)
    assert isinstance(demo, gr.Blocks)
    rgb = cv2.cvtColor(synthetic_fundus(256), cv2.COLOR_BGR2RGB)
    fn = next(f.fn for f in demo.fns.values() if f.api_name == "predict")
    probs, over, md = fn(rgb)
    assert set(probs) == {"normal", "cataract"} and over.shape == (64, 64, 3)
    assert "Prediksi" in md
    _, _, md_bad = fn(np.full((300, 300, 3), (90, 150, 200), np.uint8))
    assert "bukan foto fundus" in md_bad


def test_mounted_app_serves_ui_and_api(predictor):
    pytest.importorskip("gradio")
    from fastapi.testclient import TestClient

    from katarak.serving.api import create_app

    c = TestClient(create_app(predictor=predictor, with_ui=True))
    assert c.get("/health").json()["status"] == "ok"
    assert c.get("/").status_code == 200


# --------------------------------------------------------------------------- model store
def test_model_store_resolve_and_download(model_path, tmp_path, monkeypatch):
    from katarak.serving import model_store

    monkeypatch.delenv("KATARAK_MODEL_PATH", raising=False)
    assert model_store.resolve_model(model_path) == model_path
    with pytest.raises(FileNotFoundError):
        model_store.resolve_model(tmp_path / "x.pt")
    sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    url = model_path.as_uri()  # file:// — tanpa jaringan
    got = model_store.download(url, sha, cache_dir=tmp_path / "cache")
    assert got.read_bytes() == model_path.read_bytes()
    with pytest.raises(ValueError):
        model_store.download(url, "0" * 64, cache_dir=tmp_path / "cache2")


# --------------------------------------------------------------------------- benchmark
def test_benchmark_runs(model_path, tmp_path):
    from katarak.cli import main

    out = tmp_path / "bench.json"
    main(["benchmark", "--cnn", str(model_path), "-n", "2", "-o", str(out)])
    import json

    res = json.loads(out.read_text())
    assert res["models"]["cnn"]["predict"]["n"] == 2
