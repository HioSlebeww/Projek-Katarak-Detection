"""Export CNN ke ONNX untuk inferensi di browser (demo statis GitHub Pages, ONNX Runtime Web).

Grad-CAM butuh gradien, padahal runtime browser hanya menjalankan forward. Untuk backbone yang
diakhiri ``feature map → global average pooling → Linear`` (EfficientNet/MobileNet di sini),
Grad-CAM pada feature map terakhir identik secara matematis dengan CAM:

    logit = Σ_k w_k · mean(A_k) + b   ⇒   ∂logit/∂A_k(i,j) = w_k / (H·W)   (konstan)
    Grad-CAM = ReLU(Σ_k mean(∂logit/∂A_k) · A_k) = ReLU(Σ_k w_k/(H·W) · A_k)

Jadi CAM bisa dihitung DI DALAM graph ONNX. Model ekspor punya dua output: ``prob`` (B,)
probabilitas katarak dan ``cam`` (B, S, S) di [0, 1] untuk kelas yang diprediksi, sama
dengan ``GradCAM(model)(x, target="predicted")``. Paritasnya diverifikasi saat ekspor.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .. import __version__
from .data import IMAGENET_MEAN, IMAGENET_STD
from .gradcam import GradCAM
from .predictor import CNNPredictor, file_sha256

SUPPORTED_PREPROCESSING = ("crop_fundus", "circle_mask", "harmonize_size", "jpeg_quality")


class ProbCamModel(nn.Module):
    """x (B,3,S,S) ternormalisasi → (prob (B,), cam (B,S,S)). Lihat docstring modul."""

    def __init__(self, model: nn.Module):
        super().__init__()
        bb = model.backbone
        head = getattr(bb, "classifier", None)
        passthrough = isinstance(head, nn.Identity) or (isinstance(head, nn.Sequential)
                                                        and len(head) == 0)
        if not (hasattr(bb, "features") and hasattr(bb, "avgpool") and passthrough):
            raise ValueError("Ekspor CAM hanya untuk backbone features → avgpool → Linear "
                             "(EfficientNet/MobileNet).")
        if model.cam_layer is not bb.features[-1]:
            raise ValueError("cam_layer harus feature map terakhir agar CAM = Grad-CAM.")
        self.features = bb.features
        self.linear = model.head[-1]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        acts = self.features(x)                                     # (B, K, h, w)
        logit = self.linear(acts.mean(dim=(2, 3))).squeeze(1)       # = avgpool + Linear
        sign = torch.where(logit >= 0, 1.0, -1.0)                   # target = kelas prediksi
        w = self.linear.weight[0].view(1, -1, 1, 1) / (acts.shape[2] * acts.shape[3])
        cam = F.relu((w * acts).sum(1, keepdim=True) * sign.view(-1, 1, 1, 1))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        lo = cam.amin(dim=(1, 2), keepdim=True)
        hi = cam.amax(dim=(1, 2), keepdim=True)
        cam = (cam - lo) / (hi - lo + 1e-8)
        return torch.sigmoid(logit), cam


def _check_preprocessing(pre) -> dict:
    if pre.harmonize_blur:
        raise ValueError("harmonize_blur belum didukung oleh preprocessing JavaScript.")
    return {k: getattr(pre, k) for k in SUPPORTED_PREPROCESSING} | {"image_size": pre.image_size}


def export_onnx(model_path: str | Path, output_dir: str | Path, opset: int = 18,
                n_check: int = 4, seed: int = 0) -> dict:
    """Tulis ``model.onnx`` + ``model.json`` (metadata untuk web) ke ``output_dir``.

    Return metadata, termasuk selisih maksimum ONNX Runtime vs PyTorch (prob & CAM).
    """
    import onnx
    import onnxruntime as ort

    pred = CNNPredictor(model_path)
    model = pred.model.eval()
    size = pred.cfg.preprocessing.image_size
    pre = _check_preprocessing(pred.cfg.preprocessing)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    onnx_path = out / "model.onnx"

    wrapper = ProbCamModel(model).eval()
    dummy = torch.zeros(1, 3, size, size)
    with tempfile.TemporaryDirectory() as tmp:
        # Exporter dynamo menyimpan bobot sebagai file eksternal; untuk web digabung jadi 1 file.
        tmp_path = Path(tmp) / "model.onnx"
        torch.onnx.export(
            wrapper, (dummy,), str(tmp_path), input_names=["input"],
            output_names=["prob", "cam"],
            dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=64)},),
            opset_version=opset, dynamo=True, verbose=False,
        )
        onnx.save_model(onnx.load(str(tmp_path), load_external_data=True), str(onnx_path),
                        save_as_external_data=False)
    opset = next(o.version for o in onnx.load(str(onnx_path)).opset_import
                 if o.domain in ("", "ai.onnx"))

    # Paritas: ONNX Runtime vs PyTorch (forward asli + GradCAM berbasis gradien).
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(rng.normal(0, 1, (n_check, 3, size, size)).astype(np.float32))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    prob_onnx, cam_onnx = sess.run(None, {"input": x.numpy()})
    with torch.no_grad():
        prob_torch = torch.sigmoid(model(x)).numpy()
    gc = GradCAM(model)
    try:
        cam_torch, _ = gc(x, target="predicted")
    finally:
        gc.remove()
    parity = {
        "n": n_check,
        "max_abs_prob_diff": float(np.abs(prob_onnx - prob_torch).max()),
        "max_abs_cam_diff_vs_gradcam": float(np.abs(cam_onnx - cam_torch).max()),
    }

    meta = {
        "format": "katarak-onnx-v1",
        "package_version": __version__,
        "experiment": pred.cfg.experiment_name,
        "arch": pred.cfg.deep.arch,
        "class_names": pred.class_names,
        "threshold": pred.threshold,
        "input": {"name": "input", "layout": "NCHW", "dtype": "float32",
                  "size": size, "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        "outputs": {"prob": "probabilitas katarak (B,)",
                    "cam": "Grad-CAM kelas prediksi (B,S,S) di [0,1]"},
        "preprocessing": pre,
        "parameters": pred.info["parameters"],
        "source_model_sha256": pred.sha256,
        "onnx_sha256": file_sha256(onnx_path),
        "onnx_bytes": onnx_path.stat().st_size,
        "opset": opset,
        "parity": parity,
    }
    (out / "model.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
                                    encoding="utf-8")
    return meta
