import json
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
import yaml

from cataract_detection.cli import main
from cataract_detection.data import load_dataset
from cataract_detection.pipeline import evaluate, load_artifact, predict, train


def test_train_evaluate_predict_roundtrip(experiment, tmp_path):
    # Training must not need/access the validation directory.
    experiment["data"]["valid_dir"] = str(tmp_path / "nonexistent")
    result = train(experiment)
    model_path = result["model_path"]
    assert result["train_counts"] == {"normal": 3, "cataract": 3}
    artifact = load_artifact(model_path)
    assert artifact["classifier"].n_features_in_ == 4  # target never enters the features
    assert len(artifact["metadata"]["training_manifest"]) == 6
    report_path = tmp_path / "reports/result.json"
    report = evaluate(model_path, tmp_path / "valid", report_path)
    assert report["n_samples"] == 6
    assert np.asarray(report["confusion_matrix"]).sum() == 6
    assert 0 <= report["metrics"]["roc_auc"] <= 1
    assert json.loads(report_path.read_text()) == report
    image = tmp_path / "valid/cataract/0.png"
    prediction = predict(model_path, image)
    assert prediction["predicted_class"] in {"normal", "cataract"}
    assert sum(prediction["probabilities"].values()) == pytest.approx(1)
    assert "belum dikalibrasi" in prediction["probability_note"]
    # Same seed, input order and environment -> same predicted probabilities.
    assert predict(train(experiment)["model_path"], image) == prediction


def test_evaluation_rejects_train_overlap(experiment, tmp_path):
    model_path = train(experiment)["model_path"]
    with pytest.raises(ValueError, match="Data leakage"):
        evaluate(model_path, tmp_path / "train", tmp_path / "report.json")
    assert not (tmp_path / "report.json").exists()


def test_duplicate_inside_split_is_rejected(experiment, tmp_path):
    shutil.copyfile(tmp_path / "train/normal/0.png", tmp_path / "train/cataract/copy.png")
    with pytest.raises(ValueError, match="Duplicate image"):
        train(experiment)


def test_missing_class_is_rejected(experiment, tmp_path):
    shutil.rmtree(tmp_path / "train/cataract")
    with pytest.raises(ValueError, match="both classes"):
        load_dataset(tmp_path / "train", experiment["features"])


def test_unknown_class_is_rejected(experiment, tmp_path):
    (tmp_path / "train/unknown").mkdir()
    with pytest.raises(ValueError, match="Unexpected class"):
        train(experiment)


def test_cli_roundtrip(experiment, tmp_path, capsys):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(experiment), encoding="utf-8")
    assert main(["train", "--config", str(config_path)]) == 0
    model_path = json.loads(capsys.readouterr().out)["model_path"]
    assert (
        main(
            [
                "evaluate",
                "--model",
                model_path,
                "--data-dir",
                str(tmp_path / "valid"),
                "--output",
                str(tmp_path / "result.json"),
            ]
        )
        == 0
    )
    capsys.readouterr()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "cataract_detection",
            "predict",
            str(tmp_path / "valid/normal/0.png"),
            "--model",
            model_path,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "predicted_class" in json.loads(result.stdout)


def test_cli_missing_dataset_returns_friendly_error(tmp_path, capsys):
    config = tmp_path / "config.yaml"
    config.write_text("{}", encoding="utf-8")
    assert main(["train", "--config", str(config)]) == 1
    output = capsys.readouterr()
    assert "Dataset directory does not exist" in output.err
    assert not output.out


def test_unsupported_artifact(tmp_path):
    path = Path(tmp_path / "model.joblib")
    joblib.dump({"schema_version": 999}, path)
    with pytest.raises(ValueError, match="Unsupported"):
        load_artifact(path)


def test_probability_tie_resolves_to_normal(experiment, tmp_path, monkeypatch):
    import cataract_detection.pipeline as pipeline

    model_path = train(experiment)["model_path"]
    monkeypatch.setattr(pipeline, "cataract_probability", lambda artifact, x: np.full(len(x), 0.5))
    result = predict(model_path, tmp_path / "valid/normal/0.png")
    assert result["predicted_class"] == "normal"
    report = evaluate(model_path, tmp_path / "valid", tmp_path / "report.json")
    assert report["confusion_matrix"] == [[3, 0], [3, 0]]


def test_cli_malformed_yaml_returns_friendly_error(tmp_path, capsys):
    path = tmp_path / "broken.yaml"
    path.write_text("model: [", encoding="utf-8")
    assert main(["train", "--config", str(path)]) == 1
    assert "Error:" in capsys.readouterr().err
