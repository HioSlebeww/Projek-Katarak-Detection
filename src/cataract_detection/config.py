"""Validated, portable experiment configuration."""

import math
from copy import deepcopy
from pathlib import Path

import yaml

DEFAULTS = {
    "data": {"train_dir": "data/train", "valid_dir": "data/valid"},
    "features": {
        "image_size": [128, 128],
        "distances": [1],
        "angles": [0.0],
        "levels": 256,
        "properties": ["contrast", "correlation", "energy", "homogeneity"],
    },
    "model": {"n_estimators": 100, "random_state": 42, "n_jobs": -1},
    "output_dir": "artifacts/baseline",
}
PROPERTIES = {"contrast", "dissimilarity", "homogeneity", "ASM", "energy", "correlation"}


def validate_features(config: dict) -> None:
    if not isinstance(config, dict) or set(config) != set(DEFAULTS["features"]):
        raise ValueError("features must contain image_size, distances, angles, levels, properties")
    size = config["image_size"]
    if (
        not isinstance(size, list)
        or len(size) != 2
        or any(type(n) is not int or n < 2 for n in size)
    ):
        raise ValueError("image_size must be two integers >= 2")
    distances = config["distances"]
    if (
        not isinstance(distances, list)
        or not distances
        or any(type(n) is not int or n < 1 or n >= min(size) for n in distances)
    ):
        raise ValueError("distances must be positive integers smaller than image dimensions")
    angles = config["angles"]
    if (
        not isinstance(angles, list)
        or not angles
        or any(type(a) not in (int, float) or not math.isfinite(a) for a in angles)
    ):
        raise ValueError("angles must be a non-empty list of finite radians")
    if type(config["levels"]) is not int or not 2 <= config["levels"] <= 256:
        raise ValueError("levels must be an integer between 2 and 256")
    props = config["properties"]
    if (
        not isinstance(props, list)
        or not props
        or any(not isinstance(p, str) or p not in PROPERTIES for p in props)
        or len(set(props)) != len(props)
    ):
        raise ValueError(f"properties must be unique values from {sorted(PROPERTIES)}")


def load_config(path: str | Path) -> dict:
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as handle:
        supplied = yaml.safe_load(handle)
    if not isinstance(supplied, dict):
        raise ValueError("Configuration must be a YAML mapping")
    unknown = set(supplied) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    config = deepcopy(DEFAULTS)
    for key, value in supplied.items():
        if isinstance(config[key], dict):
            if not isinstance(value, dict) or set(value) - set(config[key]):
                raise ValueError(f"Invalid keys or mapping for {key}")
            config[key].update(value)
        else:
            config[key] = value
    validate_features(config["features"])
    model = config["model"]
    if type(model["n_estimators"]) is not int or model["n_estimators"] < 1:
        raise ValueError("n_estimators must be a positive integer")
    if type(model["random_state"]) is not int or not 0 <= model["random_state"] < 2**32:
        raise ValueError("random_state must be an integer in [0, 2**32)")
    if type(model["n_jobs"]) is not int or model["n_jobs"] == 0:
        raise ValueError("n_jobs must be a non-zero integer")
    for container, key in (
        (config["data"], "train_dir"),
        (config["data"], "valid_dir"),
        (config, "output_dir"),
    ):
        value = container[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty path")
        container[key] = str((path.parent / value).resolve())
    return config
