"""Demo statis (GitHub Pages): preprocessing JavaScript harus identik dengan OpenCV.

Browser tidak menjalankan Python, jadi crop → masker lingkaran → resize di-port ke
`web/js/preprocess.js`. Test ini menjalankan port tersebut di Node dan membandingkannya dengan
`preprocess_rgb` (tanpa langkah JPEG, yang di browser memakai encoder <canvas>).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from katarak.benchmark import synthetic_fundus
from katarak.config import PreprocessingConfig
from katarak.deep.data import preprocess_rgb
from katarak.quality import fundus_check

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "tests" / "js" / "preprocess_cli.mjs"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js tidak tersedia")

PRE = {"crop_fundus": True, "circle_mask": 0.95, "harmonize_size": 224, "jpeg_quality": None,
       "image_size": 224}


def _run_js(rgb: np.ndarray, pre: dict, tmp_path: Path) -> tuple[np.ndarray, dict]:
    h, w = rgb.shape[:2]
    (tmp_path / "in.rgb").write_bytes(np.ascontiguousarray(rgb).tobytes())
    (tmp_path / "pre.json").write_text(json.dumps(pre))
    res = subprocess.run(
        [NODE, str(CLI), str(tmp_path / "in.rgb"), str(w), str(h), str(tmp_path / "pre.json"),
         str(tmp_path / "out.rgb")], capture_output=True, text=True, check=True, timeout=120)
    meta = json.loads(res.stdout)
    out = np.frombuffer((tmp_path / "out.rgb").read_bytes(), np.uint8)
    return out.reshape(meta["height"], meta["width"], 3), meta["check"]


def _cases():
    big = synthetic_fundus(1000, seed=1)                       # downscale INTER_AREA non-integer
    wide = cv2.copyMakeBorder(synthetic_fundus(700, seed=2), 40, 40, 160, 160,
                              cv2.BORDER_CONSTANT)              # latar hitam lebar, crop
    eyepacs = synthetic_fundus(900, seed=3)[120:-120]           # lingkaran terpotong atas/bawah
    small = synthetic_fundus(150, seed=4)                       # upscale INTER_CUBIC
    exact = synthetic_fundus(448, seed=5)                       # skala integer
    return {"big": big, "wide": wide, "eyepacs": eyepacs, "small": small, "exact": exact}


@pytest.mark.parametrize("name", list(_cases()))
def test_js_preprocessing_matches_opencv(name, tmp_path):
    bgr = _cases()[name]
    cfg = PreprocessingConfig(image_size=224, crop_fundus=True, circle_mask=0.95,
                              harmonize_size=224, jpeg_quality=None)
    ref = preprocess_rgb(bgr, cfg).astype(int)
    out, _ = _run_js(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), PRE, tmp_path)
    assert out.shape == ref.shape
    diff = np.abs(out.astype(int) - ref)
    # OpenCV memakai float32/fixed-point, JS float64 → paling banyak beda pembulatan ±1.
    assert diff.max() <= 1, (name, diff.max())
    assert diff.mean() < 0.01, (name, diff.mean())


def test_js_fundus_check_matches_python(tmp_path):
    cases = {**_cases(), "blue": np.full((300, 400, 3), (200, 80, 20), np.uint8)}
    for name, bgr in cases.items():
        _, check = _run_js(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), PRE, tmp_path)
        assert check == fundus_check(bgr), name
