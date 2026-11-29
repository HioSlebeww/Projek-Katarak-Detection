Bobot model CNN final **`v3_cnn_masked`** (EfficientNet-B0, input 224 px, crop → masker lingkaran 0,95 → harmonisasi JPEG q75). File ini dipakai oleh demo GitHub Pages, `katarak serve`, dan Docker/HF Spaces.

| | |
|---|---|
| File | `model.pt` (16,3 MB, berisi bobot + config preprocessing) |
| SHA-256 | `61f89bf41ec9fcf7063629e9698d6f4339394564ef32a38a9f0ce52477a96dbc` |
| Test terkunci (n = 140) | 140/140 benar, CI 95% exact akurasi ≥ 97,4% |
| Lintas sumber (protokol D) | 100% |

```bash
export KATARAK_MODEL_URL=https://github.com/HioSlebeww/Projek-Katarak-Detection/releases/download/model-v3-cnn-masked/model.pt
export KATARAK_MODEL_SHA256=61f89bf41ec9fcf7063629e9698d6f4339394564ef32a38a9f0ce52477a96dbc
katarak serve        # diunduh sekali & diverifikasi SHA-256
```

Detail & keterbatasan: [Model Card](https://github.com/HioSlebeww/Projek-Katarak-Detection/blob/main/docs/MODEL_CARD_CNN.md).

> ⚠️ **Bukan alat diagnosis medis.** Model riset/portofolio, dilatih pada satu dataset publik (AMDNet23, lisensi belum terverifikasi) dan belum divalidasi secara klinis maupun eksternal.
