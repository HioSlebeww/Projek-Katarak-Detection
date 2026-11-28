import cv2
import numpy as np
import pytest
from skimage.feature import graycomatrix, graycoprops

from cataract_detection.features import extract_features, feature_names, preprocess


def test_matches_original_notebook_extraction(tmp_path, feature_config):
    path = tmp_path / "image.png"
    image = np.random.default_rng(1).integers(0, 256, (43, 51, 3), dtype=np.uint8)
    assert cv2.imwrite(str(path), image)
    gray = cv2.cvtColor(cv2.resize(image, (128, 128)), cv2.COLOR_BGR2GRAY)
    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    expected = [graycoprops(glcm, name)[0, 0] for name in feature_config["properties"]]
    np.testing.assert_allclose(extract_features(path, feature_config), expected)
    assert len(feature_names(feature_config)) == 4


def test_white_image_quantization_and_constant_features(tmp_path, feature_config):
    path = tmp_path / "white.png"
    assert cv2.imwrite(str(path), np.full((8, 8, 3), 255, dtype=np.uint8))
    assert preprocess(path, feature_config).max() == 255
    np.testing.assert_allclose(extract_features(path, feature_config), [0, 1, 1, 1])
    feature_config["levels"] = 16
    assert preprocess(path, feature_config).max() == 15


def test_multi_distance_angle_features(tmp_path, feature_config):
    path = tmp_path / "image.png"
    assert cv2.imwrite(str(path), np.zeros((8, 8, 3), dtype=np.uint8))
    feature_config.update(distances=[1, 2], angles=[0, np.pi / 2])
    result = extract_features(path, feature_config)
    assert result.shape == (16,)
    assert len(feature_names(feature_config)) == 16
    assert np.isfinite(result).all()


def test_missing_and_corrupt_images(tmp_path, feature_config):
    with pytest.raises(ValueError, match="does not exist"):
        extract_features(tmp_path / "missing.png", feature_config)
    path = tmp_path / "bad.png"
    path.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="Cannot decode"):
        extract_features(path, feature_config)
