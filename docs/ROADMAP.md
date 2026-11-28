# Roadmap: Deteksi Katarak → Portofolio ML Engineer / Data Scientist

> Target peran: **ML Engineer / Data Scientist**. Prioritas utama adalah *kualitas
> eksperimen & evaluasi* (Fase 2–3). Deployment dibuat secukupnya (Fase 4) sebagai bukti
> model bisa dipakai, bukan proyek frontend.

Status: ✅ selesai · 🔄 sedang dikerjakan · ⬜ belum

---

## 1. Titik Awal (notebook skripsi)

| Aspek | Kondisi |
|---|---|
| Data | Fundus retina, 2 kelas. Train 800 (400/400), valid 201 (101/100) |
| Metode | Resize 128 → grayscale → GLCM (d=1, 0°, 256 level) → 4 fitur → Random Forest (100 pohon) |
| Hasil | Akurasi 94,53% · Presisi 94,95% · Recall 94,00% · F1 94,47% |

**Risiko utama yang harus dijawab:** gambar normal (`1_left.jpg`, mirip ODIR) dan katarak
(`_90_4479779.jpg`) kemungkinan berasal dari sumber berbeda → model mungkin mempelajari
*sumber gambar*, bukan katarak (shortcut learning). Kalau berhasil membuktikan/menangani ini,
proyek ini akan menonjol dibanding proyek "akurasi 95%" pada umumnya.

---

## 2. Rencana

### ✅ Fase 0 — Fondasi Repo
- [x] `pyproject.toml`, `requirements.txt`, `.gitignore` (data & artefak tidak di-commit), LICENSE
- [x] README dengan hasil baseline, quickstart lokal & Colab, disclaimer medis
- [x] `data/README.md` (struktur dataset)
- [ ] **Isi sumber + lisensi dataset** di `data/README.md` ← perlu info dari pemilik proyek
- [ ] (Opsional) simpan notebook skripsi di `notebooks/01_baseline_glcm_rf.ipynb`

### ✅ Fase 1 — Refactor Notebook → Package Python
- [x] `src/katarak/`: `data`, `preprocessing`, `features`, `models`, `metrics`, `train`, `inference`, `cli`
- [x] Config YAML; `configs/baseline_glcm_rf.yaml` = reproduksi persis skripsi (dibuktikan dengan test)
- [x] CLI: `katarak train | evaluate | predict | audit`
- [x] Artefak otomatis: model bundle, `metrics.json`, confusion matrix, prediksi per gambar, feature importance
- [x] Cache fitur (eksperimen berikutnya instan), ekstraksi paralel, gambar rusak dilewati dengan aman
- [x] 16 test (pytest) + CI GitHub Actions (ruff + pytest, Python 3.10 & 3.12)

### 🔄 Fase 2 — Evaluasi yang Ketat & Data-Centric (inti portofolio DS)
- [x] Tool `katarak audit`: duplikat/leakage lintas split, statistik per kelas, **uji shortcut metadata**
- [x] Metrik medis: sensitivity, specificity, ROC-AUC; stratified 5-fold CV di data train
- [ ] **Jalankan audit + baseline pada dataset asli**, catat hasilnya di README
- [ ] Split ulang train / val / **test terkunci** (stratified, tanpa near-duplicate lintas split)
- [ ] Eksperimen ablation (satu perubahan per eksperimen, semuanya dicatat):
  - [ ] ukuran gambar 128 vs 256; level GLCM 256 vs 64 vs 32
  - [ ] multi-jarak & multi-sudut, agregasi `mean_range`
  - [ ] crop ROI fundus, CLAHE
  - [ ] fitur tambahan: LBP, histogram warna HSV, statistik orde pertama
- [ ] Perbandingan model: RF, Extra Trees, SVM, Logistic Regression, KNN, XGBoost/LightGBM
- [ ] Hyperparameter tuning (Optuna / `RandomizedSearchCV`) **hanya di data train/CV**
- [ ] Mitigasi bias sumber: samakan resolusi/kompresi, uji model pada gambar yang di-"re-encode",
      atau tambah data normal & katarak dari sumber yang sama
- [ ] Statistik: confidence interval (bootstrap) untuk metrik test, uji McNemar antar model
- [ ] Interpretabilitas: SHAP untuk model GLCM, analisis error (gambar yang salah prediksi)
- [ ] Tracking eksperimen: MLflow (atau minimal tabel `results.csv` otomatis)
- [ ] Notebook laporan: `notebooks/02_data_audit.ipynb`, `notebooks/03_experiments.ipynb`

### ⬜ Fase 3 — Deep Learning & Explainability ⭐
- [ ] PyTorch + `timm`: EfficientNet-B0 / MobileNetV3 / ResNet50 (transfer learning)
- [ ] Augmentasi, early stopping, LR scheduler, seed; evaluasi di **test set yang sama**
- [ ] **Grad-CAM**: apakah model melihat lensa/kekeruhan atau tepi gambar/latar? (bukti tidak ada shortcut)
- [ ] (Opsional) GLCM + embedding CNN digabung; kalibrasi probabilitas (reliability diagram)
- [ ] (Opsional) uji generalisasi pada dataset eksternal; ekstensi multi-kelas (glaukoma, DR) dari ODIR
- [ ] Tabel perbandingan akhir: akurasi, sensitivity, specificity, ROC-AUC, ukuran model, latency

### ⬜ Fase 4 — Serving Minimal (bukti produksi, gaya MLE)
- [ ] FastAPI `POST /predict` memakai `CataractClassifier` yang sudah ada + `GET /health`
- [ ] Demo **Gradio/Streamlit** (upload → prediksi + probabilitas + Grad-CAM + disclaimer)
- [ ] Dockerfile; deploy ke **Hugging Face Spaces**; model di HF Hub / GitHub Releases
- [ ] (Opsional) export ONNX & benchmark latency CPU

### ⬜ Fase 5 — Dokumentasi & Presentasi
- [ ] `docs/MODEL_CARD.md`: data, metrik + CI, keterbatasan, risiko bias, *intended use*
- [ ] README final: link demo, GIF, diagram, tabel hasil, contoh Grad-CAM, *Limitations*
- [ ] Artikel LinkedIn/Medium: *"Akurasi 95% — tapi apakah modelnya benar-benar melihat katarak?"*
- [ ] Pin repo di GitHub, update CV

---

## 3. Urutan Kerja Berikutnya (konkret)

1. Jalankan di Colab (dataset Anda ada di Drive):
   ```
   !katarak audit -c configs/baseline_glcm_rf.yaml --data-root /content/drive/MyDrive/datasets
   !katarak train -c configs/baseline_glcm_rf.yaml --data-root /content/drive/MyDrive/datasets
   !katarak train -c configs/glcm_rf_improved.yaml --data-root /content/drive/MyDrive/datasets
   ```
2. Kirim isi `artifacts/audit/audit_report.md` dan kedua `metrics.json`.
3. Berdasarkan hasil audit → putuskan strategi split/mitigasi bias → lanjut ablation & perbandingan model.

## 4. Skill yang Ditunjukkan ke Rekruter

| Skill | Bukti di repo |
|---|---|
| Software engineering untuk ML | package, config, CLI, test, CI |
| Evaluasi yang benar | CV, test terkunci, CI bootstrap, metrik medis |
| Data-centric thinking | audit leakage & shortcut, mitigasi bias |
| Feature engineering klasik | GLCM multi-skala, LBP, ablation |
| Deep learning & XAI | transfer learning, Grad-CAM, kalibrasi |
| MLOps dasar | tracking eksperimen, Docker, API, deploy |

## 5. Contoh Poin CV

> **Cataract Detection from Fundus Images** — Refactored a thesis notebook into a tested,
> config-driven ML package (Python, scikit-learn, OpenCV, CI). Built a dataset audit tool that
> detects cross-split leakage and source-bias shortcuts; compared GLCM-based classical models
> with CNN transfer learning (PyTorch) using locked test-set evaluation, bootstrap CIs and
> Grad-CAM; served the best model via FastAPI/Gradio on Hugging Face Spaces.
