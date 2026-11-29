"""Benchmark latensi inferensi di CPU: GLCM + RF vs CNN (± Grad-CAM), satu gambar per panggilan.

Mengukur end-to-end per gambar dari file: baca → preprocessing → fitur/forward → probabilitas.
Isi gambar tidak memengaruhi latensi secara berarti, jadi gambar sintetis mirip fundus dipakai
bila tidak ada gambar yang diberikan.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np


def synthetic_fundus(size: int = 1024, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.uint8)
    img[:] = (40, 80, 170)
    img = cv2.add(img, rng.integers(0, 40, img.shape, dtype=np.uint8))
    for _ in range(25):
        p1, p2 = rng.integers(0, size, 2), rng.integers(0, size, 2)
        cv2.line(img, tuple(map(int, p1)), tuple(map(int, p2)), (30, 30, 110), 4)
    mask = np.zeros((size, size), np.uint8)
    cv2.circle(mask, (size // 2, size // 2), int(size * 0.46), 255, -1)
    img[mask == 0] = 0
    return img


def _time(fn, n: int, warmup: int = 3) -> dict:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    return {"n": n, "p50_ms": round(statistics.median(ts), 1),
            "p95_ms": round(ts[min(n - 1, int(round(0.95 * (n - 1))))], 1),
            "mean_ms": round(statistics.fmean(ts), 1)}


def run_benchmark(cnn_model: str | None = None, glcm_model: str | None = None,
                  image: str | None = None, n: int = 30, threads: int | None = None,
                  output: str | None = None) -> dict:
    from .preprocessing import read_image

    tmpdir = tempfile.mkdtemp()
    if image is None:
        image = str(Path(tmpdir) / "fundus.jpg")
        cv2.imwrite(image, synthetic_fundus())
    img_shape = read_image(image).shape
    res: dict = {"image": {"path": Path(image).name, "shape": list(img_shape)},
                 "cpu": platform.processor() or platform.machine(),
                 "cpu_count": os.cpu_count(), "models": {}}

    if glcm_model:
        from .inference import CataractClassifier

        t0 = time.perf_counter()
        clf = CataractClassifier.load(glcm_model)
        load_ms = (time.perf_counter() - t0) * 1000
        res["models"]["glcm_rf"] = {
            "file_mb": round(Path(glcm_model).stat().st_size / 1e6, 2),
            "load_ms": round(load_ms, 1),
            "predict": _time(lambda: clf.predict_paths([image], n_jobs=1), n),
        }

    if cnn_model:
        import torch

        from .deep.predictor import CNNPredictor

        if threads:
            torch.set_num_threads(threads)
        t0 = time.perf_counter()
        pred = CNNPredictor(cnn_model, device="cpu")
        load_ms = (time.perf_counter() - t0) * 1000
        res["models"]["cnn"] = {
            "arch": pred.info["arch"], "parameters": pred.info["parameters"],
            "file_mb": round(Path(cnn_model).stat().st_size / 1e6, 2),
            "load_ms": round(load_ms, 1), "torch_threads": torch.get_num_threads(),
            "predict": _time(lambda: pred.predict(read_image(image)), n),
            "predict_gradcam": _time(lambda: pred.explain(read_image(image)), max(5, n // 3)),
        }

    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res
