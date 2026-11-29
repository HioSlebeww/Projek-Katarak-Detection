---
title: Deteksi Katarak (Fundus)
emoji: 👁️
colorFrom: indigo
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: EfficientNet-B0 + Grad-CAM, evaluasi bebas kebocoran
---

# Deteksi Katarak dari Foto Fundus

Demo dari [HioSlebeww/Projek-Katarak-Detection](https://github.com/HioSlebeww/Projek-Katarak-Detection):
unggah foto fundus retina untuk melihat prediksi normal/katarak, probabilitas, dan Grad-CAM.
REST API tersedia di `/docs`.

- Model: EfficientNet-B0 (`v3_cnn_masked`). Test terkunci 140/140 (CI 95% exact ≥ 97,4%), protokol
  lintas sumber 100%. Lihat
  [Model Card](https://github.com/HioSlebeww/Projek-Katarak-Detection/blob/main/docs/MODEL_CARD_CNN.md).
- Keterbatasan: satu dataset publik (AMDNet23), test berasal dari sumber yang sama, dan belum ada
  validasi eksternal.

> ⚠️ **Bukan alat diagnosis medis.** Untuk edukasi/riset. Konsultasikan ke dokter mata.
