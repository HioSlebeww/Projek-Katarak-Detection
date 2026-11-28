from pathlib import Path

import pytest

from cataract_detection.config import load_config, validate_features


def test_paths_are_relative_to_config(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text("model:\n  n_estimators: 5\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path.parent)
    config = load_config(path)
    assert Path(config["data"]["train_dir"]) == tmp_path / "data/train"
    assert config["features"]["levels"] == 256
    assert config["model"]["random_state"] == 42


@pytest.mark.parametrize(
    "text",
    [
        "[]",
        "typo: 1",
        "model:\n  typo: 1",
        "model:\n  n_estimators: 0",
        "model:\n  random_state: -1",
        "model:\n  n_jobs: 0",
        "data:\n  train_dir: null",
    ],
)
def test_invalid_config(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)


@pytest.mark.parametrize(
    "key,value",
    [
        ("levels", 257),
        ("image_size", [0, 128]),
        ("distances", [0]),
        ("distances", [128]),
        ("angles", [float("nan")]),
        ("properties", ["unknown"]),
        ("properties", []),
    ],
)
def test_invalid_features(feature_config, key, value):
    feature_config[key] = value
    with pytest.raises(ValueError):
        validate_features(feature_config)
