import cv2
import numpy as np
import pytest
from skimage.feature import graycomatrix, graycoprops

from katarak.config import FeatureConfig, PreprocessingConfig
from katarak.features import extract_from_path, feature_names, glcm_features


def notebook_extract_glcm_features(image_path):
    """Salinan apa adanya dari fungsi di notebook skripsi (sel #5)."""
    image = cv2.imread(image_path)
    if image is None:
        return None
    image = cv2.resize(image, (128, 128))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    return [
        graycoprops(glcm, "contrast")[0, 0],
        graycoprops(glcm, "correlation")[0, 0],
        graycoprops(glcm, "energy")[0, 0],
        graycoprops(glcm, "homogeneity")[0, 0],
    ]


def test_baseline_matches_notebook(synthetic_dataset):
    """Config default harus menghasilkan fitur yang identik dengan notebook skripsi."""
    for path in sorted((synthetic_dataset / "valid").rglob("*.*"))[:6]:
        expected = notebook_extract_glcm_features(str(path))
        got = extract_from_path(path, PreprocessingConfig(), FeatureConfig())
        np.testing.assert_allclose(got, expected, rtol=1e-12)


def test_baseline_feature_names():
    assert feature_names(FeatureConfig()) == ["contrast", "correlation", "energy", "homogeneity"]


@pytest.mark.parametrize(
    "aggregate,expected_len",
    [("none", 7 * 3 * 4), ("mean", 7 * 3), ("mean_range", 7 * 3 * 2)],
)
def test_extended_features_shape(aggregate, expected_len):
    cfg = FeatureConfig(
        distances=[1, 2, 3],
        angles=[0, 45, 90, 135],
        levels=64,
        properties=["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM",
                    "entropy"],
        aggregate=aggregate,
    )
    gray = np.random.default_rng(1).integers(0, 256, (64, 64), dtype=np.uint8)
    feats = glcm_features(gray, cfg)
    assert feats.shape == (expected_len,)
    assert len(feature_names(cfg)) == expected_len
    assert np.isfinite(feats).all()


def test_entropy_constant_image_is_zero():
    cfg = FeatureConfig(properties=["entropy"])
    assert glcm_features(np.full((32, 32), 7, np.uint8), cfg)[0] == pytest.approx(0.0)


def test_invalid_property_raises():
    with pytest.raises(ValueError):
        feature_names(FeatureConfig(properties=["tidak_ada"]))
