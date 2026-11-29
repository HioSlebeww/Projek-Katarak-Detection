"""Inferensi CNN untuk serving (API/demo): satu gambar → probabilitas + Grad-CAM.

Preprocessing diambil dari config yang tersimpan di `model.pt`, jadi demo selalu memakai
pipeline yang sama persis dengan training/evaluasi (crop → masker lingkaran → harmonisasi).
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from ..config import Config
from ..quality import fundus_check
from .data import make_transforms, preprocess_rgb
from .gradcam import GradCAM, overlay
from .models import build_cnn


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class CNNPredictor:
    def __init__(self, model_path: str | Path, device: str = "cpu"):
        self.model_path = Path(model_path)
        bundle = torch.load(self.model_path, map_location=device, weights_only=False)
        self.cfg = Config.from_dict(bundle["config"])
        self.class_names: list[str] = list(bundle.get("class_names", self.cfg.data.classes))
        self.threshold = float(bundle.get("threshold", 0.5))
        self.model = build_cnn(self.cfg.deep.arch, pretrained=False, dropout=self.cfg.deep.dropout)
        self.model.load_state_dict(bundle["state_dict"])
        self.model.to(device).eval()
        self.device = device
        self.transform = make_transforms(self.cfg.preprocessing.image_size, augment=False)
        self.sha256 = file_sha256(self.model_path)

    @property
    def info(self) -> dict:
        return {
            "experiment": self.cfg.experiment_name,
            "arch": self.cfg.deep.arch,
            "image_size": self.cfg.preprocessing.image_size,
            "threshold": self.threshold,
            "class_names": self.class_names,
            "parameters": sum(p.numel() for p in self.model.parameters()),
            "sha256": self.sha256,
            "device": self.device,
        }

    def _tensor(self, image_bgr: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
        rgb = preprocess_rgb(image_bgr, self.cfg.preprocessing)
        return self.transform(rgb).unsqueeze(0).to(self.device), rgb

    def _result(self, prob: float, image_bgr: np.ndarray, t0: float) -> dict:
        label = int(prob >= self.threshold)
        return {
            "label": self.class_names[label],
            "prob_cataract": round(prob, 6),
            "probabilities": {self.class_names[0]: round(1 - prob, 6),
                              self.class_names[1]: round(prob, 6)},
            "threshold": self.threshold,
            "input_check": fundus_check(image_bgr),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "model": self.cfg.experiment_name,
        }

    @torch.no_grad()
    def predict(self, image_bgr: np.ndarray) -> dict:
        t0 = time.perf_counter()
        x, _ = self._tensor(image_bgr)
        prob = float(torch.sigmoid(self.model(x)).item())
        return self._result(prob, image_bgr, t0)

    def explain(self, image_bgr: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
        """Prediksi + Grad-CAM kelas yang diprediksi. Return (hasil, overlay RGB, input RGB)."""
        t0 = time.perf_counter()
        x, rgb = self._tensor(image_bgr)
        cam_fn = GradCAM(self.model)
        try:
            cams, probs = cam_fn(x, target="predicted")
        finally:
            cam_fn.remove()
        return self._result(float(probs[0]), image_bgr, t0), overlay(rgb, cams[0]), rgb
