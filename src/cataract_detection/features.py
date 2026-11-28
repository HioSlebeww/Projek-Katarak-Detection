"""Shared preprocessing and feature extraction for training and inference."""

from pathlib import Path

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

from .config import validate_features


def feature_names(config: dict) -> list[str]:
    return [
        f"{prop}_d{distance}_a{angle:g}"
        for prop in config["properties"]
        for distance in config["distances"]
        for angle in config["angles"]
    ]


def preprocess(image_path: str | Path, config: dict) -> np.ndarray:
    validate_features(config)
    image_path = Path(image_path)
    if not image_path.is_file():
        raise ValueError(f"Image does not exist: {image_path}")
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {image_path}")
    image = cv2.resize(image, tuple(config["image_size"]), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Quantization is identity for 256 levels; uint16 prevents multiplication overflow.
    return (gray.astype(np.uint16) * config["levels"] // 256).astype(np.uint8)


def extract_features(image_path: str | Path, config: dict) -> np.ndarray:
    gray = preprocess(image_path, config)
    matrix = graycomatrix(
        gray,
        distances=config["distances"],
        angles=config["angles"],
        levels=config["levels"],
        symmetric=True,
        normed=True,
    )
    features = np.concatenate([graycoprops(matrix, prop).ravel() for prop in config["properties"]])
    if not np.isfinite(features).all():
        raise ValueError(f"Non-finite GLCM features for {image_path}")
    return features
