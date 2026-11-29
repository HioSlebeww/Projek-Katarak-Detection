"""REST API: ``GET /health``, ``GET /model``, ``POST /predict`` (+ demo Gradio di ``/``).

Jalankan: ``katarak serve`` (atau ``uvicorn katarak.serving.api:app``).
"""

from __future__ import annotations

import base64
import logging
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import RedirectResponse

from .. import __version__
from . import DISCLAIMER

logger = logging.getLogger(__name__)

MAX_BYTES = 10 * 1024 * 1024
MAX_SIDE = 4096


def decode_image(data: bytes) -> np.ndarray:
    if not data:
        raise HTTPException(400, "File kosong.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"File terlalu besar (maks {MAX_BYTES // 1024 // 1024} MB).")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(415, "Bukan gambar yang dapat dibaca (gunakan JPG/PNG).")
    if max(img.shape[:2]) > MAX_SIDE:  # batasi memori/latensi
        s = MAX_SIDE / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


def png_base64(rgb: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf.tobytes()).decode() if ok else ""


def create_app(predictor=None, model_path: str | None = None, with_ui: bool = True) -> FastAPI:
    """Buat aplikasi. ``predictor`` bisa disuntikkan (test); jika tidak, model dimuat sekali
    saat request pertama dari ``model_path``/env (lihat ``model_store.resolve_model``)."""
    app = FastAPI(
        title="Katarak Detection API",
        version=__version__,
        description="Klasifikasi foto fundus: normal vs katarak (EfficientNet-B0). " + DISCLAIMER,
    )
    state: dict = {"predictor": predictor}

    def get_predictor():
        if state["predictor"] is None:
            from ..deep.predictor import CNNPredictor
            from .model_store import resolve_model

            state["predictor"] = CNNPredictor(resolve_model(model_path))
        return state["predictor"]

    app.state.get_predictor = get_predictor

    @app.get("/health")
    def health() -> dict:
        try:
            p = get_predictor()
        except FileNotFoundError as e:
            raise HTTPException(503, str(e)) from e
        return {"status": "ok", "version": __version__, "model": p.info["experiment"]}

    @app.get("/model")
    def model_info() -> dict:
        return {**get_predictor().info, "disclaimer": DISCLAIMER,
                "model_card": "docs/MODEL_CARD_CNN.md"}

    @app.post("/predict")
    async def predict(
        file: Annotated[UploadFile, File(description="Foto fundus (JPG/PNG)")],
        gradcam: Annotated[bool, Query(description="Sertakan Grad-CAM (PNG base64)")] = False,
    ) -> dict:
        img = decode_image(await file.read())
        p = get_predictor()
        if gradcam:
            result, over, _ = p.explain(img)
            result["gradcam_png_base64"] = png_base64(over)
        else:
            result = p.predict(img)
        result["filename"] = file.filename
        result["disclaimer"] = DISCLAIMER
        return result

    if with_ui:
        try:
            import gradio as gr

            from .ui import build_demo
        except ImportError:
            logger.warning("gradio tidak terpasang: hanya API (tanpa demo web).")

            @app.get("/", include_in_schema=False)
            def root():
                return RedirectResponse("/docs")
        else:
            app = gr.mount_gradio_app(app, build_demo(get_predictor), path="/")
    return app


def __getattr__(name: str):  # `uvicorn katarak.serving.api:app` tanpa memuat model saat import
    if name == "app":
        return create_app()
    raise AttributeError(name)
