"""Demo web Gradio: unggah foto fundus → prediksi, probabilitas, Grad-CAM, dan peringatan input."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from . import DISCLAIMER

REPO = "https://github.com/HioSlebeww/Projek-Katarak-Detection"

INTRO = f"""
# 👁️ Deteksi Katarak dari Foto Fundus
Unggah **foto fundus retina** (bukan foto mata dari luar). Model: **EfficientNet-B0**, fine-tuned
pada data AMDNet23 dengan split per pasien. Hasil di test terkunci: **140/140 benar** (CI 95% exact:
akurasi ≥ 97,4%), dan protokol lintas sumber **100%**.
[Kode & laporan]({REPO}) · [Model Card]({REPO}/blob/main/docs/MODEL_CARD_CNN.md)

> ⚠️ **{DISCLAIMER}**
"""

HOW_TO_READ = """
**Cara membaca Grad-CAM.** Warna merah = area yang paling memengaruhi keputusan.
- Prediksi **normal**: perhatian biasanya di **diskus optik, makula, dan pembuluh darah**
  (struktur retina yang terlihat tajam).
- Prediksi **katarak**: perhatian **menyebar**, karena bukti katarak bersifat global (seluruh foto
  berkabut). Peta ini **tidak** menunjukkan "lokasi katarak". Katarak ada di lensa, bukan di retina.
"""


def _format(result: dict) -> str:
    p = result["prob_cataract"]
    label = "KATARAK" if result["label"] == "cataract" else "NORMAL"
    lines = [f"### Prediksi: **{label}**  (p katarak = {p:.3f}, threshold {result['threshold']})"]
    if 0.2 < p < 0.8:
        lines.append("🟡 **Model ragu-ragu**: probabilitas dekat threshold.")
    check = result["input_check"]
    if check["warnings"]:
        lines.append("⚠️ **Gambar mungkin bukan foto fundus yang sesuai — hasil tidak dapat "
                     "diandalkan:**")
        lines += [f"- {w}" for w in check["warnings"]]
    lines.append(f"\n<sub>Waktu proses: {result['latency_ms']} ms · model {result['model']}</sub>")
    return "\n".join(lines)


def build_demo(get_predictor: Callable):
    import gradio as gr

    def run(image: np.ndarray | None):
        if image is None:
            raise gr.Error("Unggah gambar terlebih dahulu.")
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        bgr = cv2.cvtColor(image[..., :3], cv2.COLOR_RGB2BGR)
        result, over, _ = get_predictor().explain(bgr)
        return result["probabilities"], over, _format(result)

    with gr.Blocks(title="Deteksi Katarak (fundus)") as demo:
        gr.Markdown(INTRO)
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="numpy", label="Foto fundus", sources=["upload", "clipboard"])
                btn = gr.Button("Analisis", variant="primary")
            with gr.Column():
                probs = gr.Label(num_top_classes=2, label="Probabilitas")
                cam = gr.Image(label="Grad-CAM (input setelah preprocessing)", interactive=False)
        out = gr.Markdown()
        gr.Markdown(HOW_TO_READ)
        btn.click(run, inputs=inp, outputs=[probs, cam, out], api_name="predict")
    return demo
