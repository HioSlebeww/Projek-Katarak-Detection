import numpy as np

from katarak.config import PreprocessingConfig
from katarak.preprocessing import crop_fundus, preprocess, read_image


def test_crop_fundus_removes_black_border():
    img = np.zeros((100, 120, 3), np.uint8)
    img[20:80, 30:90] = 150
    assert crop_fundus(img).shape == (60, 60, 3)


def test_crop_fundus_all_black_returns_input():
    img = np.zeros((10, 10, 3), np.uint8)
    assert crop_fundus(img).shape == img.shape


def test_preprocess_output_shape_and_dtype():
    img = np.random.default_rng(0).integers(0, 256, (90, 70, 3), dtype=np.uint8)
    out = preprocess(img, PreprocessingConfig(image_size=64, crop_fundus=True, clahe=True))
    assert out.shape == (64, 64) and out.dtype == np.uint8


def test_read_image_invalid_returns_none(tmp_path):
    bad = tmp_path / "x.jpg"
    bad.write_bytes(b"bukan gambar")
    assert read_image(bad) is None
    assert read_image(tmp_path / "tidak_ada.jpg") is None
