"""Grad-CAM + metrik kuantitatif: seberapa banyak 'perhatian' model jatuh DI LUAR retina.

Jika CNN memakai jalan pintas (tepi gambar, latar hitam, artefak kamera), massa Grad-CAM akan
terkonsentrasi di luar area fundus. Metrik ini mengubah Grad-CAM dari sekadar gambar cantik
menjadi bukti yang bisa diukur.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .models import CataractCNN


class GradCAM:
    def __init__(self, model: CataractCNN):
        self.model = model
        self._acts: torch.Tensor | None = None
        self._grads: torch.Tensor | None = None
        self._handle = model.cam_layer.register_forward_hook(self._save)

    def _save(self, _module, _inp, out):
        self._acts = out
        if out.requires_grad:  # forward biasa (no_grad) juga melewati hook ini
            out.register_hook(lambda g: setattr(self, "_grads", g))

    def remove(self) -> None:
        self._handle.remove()

    def __call__(self, x: torch.Tensor, target: str = "predicted") -> tuple[np.ndarray, np.ndarray]:
        """Return (cam N×H×W di [0,1], prob katarak N).

        target: 'cataract' (bukti untuk katarak), 'predicted' (bukti untuk kelas yang diprediksi).
        """
        self.model.eval()
        x = x.to(next(self.model.parameters()).device)
        with torch.enable_grad():
            logit = self.model(x)
            sign = torch.ones_like(logit)
            if target == "predicted":
                sign = torch.where(logit >= 0, 1.0, -1.0)
            self.model.zero_grad(set_to_none=True)
            (sign * logit).sum().backward()
        w = self._grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self._acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        cam = cam - cam.amin(dim=(1, 2), keepdim=True)
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
        return cam.detach().cpu().numpy(), torch.sigmoid(logit).detach().cpu().numpy()


def fundus_mask(rgb: np.ndarray, threshold: int = 15) -> np.ndarray:
    return rgb.max(axis=-1) > threshold


def outside_fundus_ratio(cam: np.ndarray, rgb: np.ndarray) -> tuple[float, float]:
    """(porsi massa CAM di luar retina, porsi AREA di luar retina). Rasio >1 = perhatian berlebih
    ke latar/tepi dibanding yang diharapkan jika perhatian tersebar merata."""
    mask = fundus_mask(rgb)
    out_mass = float((cam * ~mask).sum() / (cam.sum() + 1e-8))
    out_area = float((~mask).mean())
    return out_mass, out_area


def overlay(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    import matplotlib

    heat = (matplotlib.colormaps["jet"](cam)[..., :3] * 255).astype(np.float32)
    return (rgb.astype(np.float32) * (1 - alpha) + heat * alpha).clip(0, 255).astype(np.uint8)
