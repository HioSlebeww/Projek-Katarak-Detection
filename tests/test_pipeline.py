import json

import pytest

from katarak.cli import main
from katarak.config import Config
from katarak.data import load_split
from katarak.inference import CataractClassifier
from katarak.train import train


def _cfg(root, out, **model):
    cfg = Config.from_yaml("configs/baseline_glcm_rf.yaml")
    cfg.data.root = str(root)
    cfg.output_dir = str(out)
    cfg.evaluation.cv_folds = 3
    if model:
        cfg.model.name = model["name"]
        cfg.model.params = model.get("params", {})
        cfg.model.scale = True
    return cfg


def test_load_split_is_sorted_and_labeled(synthetic_dataset):
    cfg = Config()
    cfg.data.root = str(synthetic_dataset)
    df = load_split(cfg.data, "valid")
    assert len(df) == 20
    assert set(df["label"]) == {0, 1}
    for _, group in df.groupby("label"):
        assert group["path"].is_monotonic_increasing


def test_config_rejects_unknown_key():
    with pytest.raises(ValueError):
        Config.from_dict({"modle": {}})


def test_train_end_to_end(synthetic_dataset, tmp_path):
    metrics = train(_cfg(synthetic_dataset, tmp_path), n_jobs=1)
    exp = tmp_path / "baseline_glcm_rf"
    for name in ["model.joblib", "metrics.json", "config.yaml", "features_train.csv",
                 "predictions_valid.csv", "confusion_matrix_valid.png",
                 "feature_importance.csv"]:
        assert (exp / name).exists(), name
    # gambar rusak dilewati, bukan bikin crash
    assert metrics["train"]["n_samples"] == 48
    assert metrics["valid"]["accuracy"] >= 0.9
    assert metrics["cv_train"]["folds"] == 3
    assert json.loads((exp / "metrics.json").read_text())["feature_count"] == 4

    model = CataractClassifier.load(exp / "model.joblib")
    preds = model.predict_paths(sorted((synthetic_dataset / "valid" / "cataract").iterdir())[:3])
    assert list(preds["predicted_name"]) == ["cataract"] * 3
    m, _ = model.evaluate_directory(synthetic_dataset / "valid", n_jobs=1)
    assert m["accuracy"] == pytest.approx(metrics["valid"]["accuracy"])


def test_svm_model(synthetic_dataset, tmp_path):
    metrics = train(_cfg(synthetic_dataset, tmp_path, name="svm"), n_jobs=1, use_cache=False)
    assert metrics["valid"]["roc_auc"] is not None


def test_cli_predict_and_audit(synthetic_dataset, tmp_path, capsys):
    cfg = _cfg(synthetic_dataset, tmp_path)
    cfg_path = tmp_path / "cfg.yaml"
    cfg.to_yaml(cfg_path)
    main(["train", "-c", str(cfg_path), "-j", "1"])
    main(["predict", "-m", str(tmp_path / "baseline_glcm_rf" / "model.joblib"), "--json",
          str(synthetic_dataset / "valid" / "normal")])
    out = capsys.readouterr().out
    assert '"predicted_name"' in out

    main(["audit", "-c", str(cfg_path), "--output-dir", str(tmp_path / "audit")])
    audit = json.loads((tmp_path / "audit" / "audit.json").read_text())
    assert audit["unreadable"] and audit["unreadable"][0].endswith("rusak.jpg")
    # kelas sengaja dibuat beda resolusi/format -> shortcut harus terdeteksi
    assert audit["metadata_shortcut"]["cv_accuracy_mean"] > 0.9
