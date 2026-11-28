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
- [x] Sumber dataset: **AMDNet23** (Mendeley) + pemetaan ke sumber aslinya di `data/README.md`
- [ ] Konfirmasi: apakah kelas **Normal** juga diambil dari AMDNet23? (komposisinya cocok dengan Tabel 1 paper)
- [ ] (Opsional) simpan notebook skripsi di `notebooks/01_baseline_glcm_rf.ipynb`

### ✅ Fase 1 — Refactor Notebook → Package Python
- [x] `src/katarak/`: `data`, `preprocessing`, `features`, `models`, `metrics`, `train`, `inference`, `cli`
- [x] Config YAML; `configs/baseline_glcm_rf.yaml` = reproduksi persis skripsi (dibuktikan dengan test)
- [x] CLI: `katarak train | evaluate | predict | audit`
- [x] Artefak otomatis: model bundle, `metrics.json`, confusion matrix, prediksi per gambar, feature importance
- [x] Cache fitur (eksperimen berikutnya instan), ekstraksi paralel, gambar rusak dilewati dengan aman
- [x] Test pytest + CI GitHub Actions (ruff + pytest, Python 3.10 & 3.12)

### 🔄 Fase 2 — Evaluasi yang Ketat & Data-Centric (inti portofolio DS)
**Hasil run pertama pada data asli → [docs/FINDINGS.md](FINDINGS.md)**

- [x] Tool `katarak audit`: duplikat/leakage, statistik per kelas, **uji shortcut metadata**, sumber, pasien bocor
- [x] Metrik medis: sensitivity, specificity, ROC-AUC; CV **dikelompokkan per pasien**
- [x] Audit + baseline + improved pada dataset asli → baseline identik dengan skripsi (94,53%)
- [x] Temuan: shortcut metadata 93,7%, 23 salinan, 37 pasien bocor, ~60% gambar dari sumber satu-kelas
- [x] `katarak bias-report`: protokol A (asli), B (bersih), C (satu sumber), D (lintas sumber), E (probe sumber)
- [x] **Dataset bersih v2** (`katarak make-splits` → `data/splits/v2.csv`): dedup, split per pasien,
      stratifikasi kelas × sumber, test set terkunci (`evaluation.report_test`, `--eval-test`)
- [x] **Harmonisasi lintas sumber**: crop ROI → 224 px → blur σ=1 → JPEG q75 (+ varian tanpa blur)
- [x] Metrik bias bertingkat: median abs(d) sumber (melengkapi probe AUC yang jenuh)
- [x] Notebook Colab `notebooks/colab_v2_experiments.ipynb` (5 config ablation + bias-report)
- [ ] 🔄 **Jalankan notebook v2 pada data asli** → catat hasil di FINDINGS & README
- [ ] **Data tambahan**: ODIR-5K penuh sebagai data utama satu sumber; sumber lain = test eksternal
- [ ] Ablation (catat di tabel, protokol C & D sebagai metrik utama):
  - [ ] ukuran gambar, level GLCM, jarak/sudut, agregasi
  - [ ] fitur tambahan: LBP, statistik orde pertama, ukuran ketajaman (variance of Laplacian)
- [ ] Perbandingan model: RF, Extra Trees, SVM, Logistic Regression, XGBoost/LightGBM
- [ ] Hyperparameter tuning (Optuna) **di dalam CV per pasien**
- [ ] Statistik: bootstrap CI untuk metrik, uji McNemar antar model
- [ ] Interpretabilitas: SHAP; galeri gambar yang salah prediksi per sumber
- [ ] Tracking eksperimen: MLflow (atau tabel `results.csv` otomatis)

### ⬜ Fase 3 — Deep Learning & Explainability ⭐
- [ ] PyTorch + `timm`: EfficientNet-B0 / MobileNetV3 / ResNet50 (transfer learning)
- [ ] Augmentasi, early stopping, LR scheduler, seed; evaluasi dengan **protokol A–E yang sama**
      (CNN sangat rawan shortcut sumber → protokol D & Grad-CAM wajib)
- [ ] **Grad-CAM**: apakah model melihat lensa/kekeruhan atau tepi gambar/latar? (bukti tidak ada shortcut)
- [ ] (Opsional) GLCM + embedding CNN digabung; kalibrasi probabilitas (reliability diagram)
- [ ] (Opsional) uji generalisasi pada dataset eksternal; ekstensi **4 kelas AMDNet23** (Normal, Diabetes, AMD, Cataract)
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

1. Buka `notebooks/colab_v2_experiments.ipynb` di Colab → *Run all* → bagikan folder
   `katarak_results/v2` dari Drive.
2. Analisis: apakah harmonisasi menurunkan abs(d)/probe (E) dan menaikkan lintas sumber (D)?
   Pilih preprocessing terbaik.
3. Perbandingan model + tuning (Optuna) di dalam CV per pasien dengan preprocessing terpilih.
4. Evaluasi akhir **satu kali** di test set terkunci (`--eval-test`) → bootstrap CI → README.
5. Fase 3: CNN + Grad-CAM dengan manifest & protokol yang sama.

## 4. Skill yang Ditunjukkan ke Rekruter

| Skill | Bukti di repo |
|---|---|
| Software engineering untuk ML | package, config, CLI, test, CI |
| Evaluasi yang benar | CV, test terkunci, CI bootstrap, metrik medis |
| Data-centric thinking | audit leakage & shortcut, evaluasi lintas sumber, mitigasi bias |
| Feature engineering klasik | GLCM multi-skala, LBP, ablation |
| Deep learning & XAI | transfer learning, Grad-CAM, kalibrasi |
| MLOps dasar | tracking eksperimen, Docker, API, deploy |

## 5. Contoh Poin CV

> **Cataract Detection from Fundus Images** — Refactored a thesis notebook into a tested,
> config-driven ML package (Python, scikit-learn, OpenCV, CI). Built a dataset audit tool that
> revealed source confounding (class predictable at 93.7% from file metadata alone), duplicate
> leakage and patient leakage; showed the reported 94.5% accuracy dropped to 83% (sensitivity 74%)
> under cross-source evaluation, then compared GLCM-based classical models
> with CNN transfer learning (PyTorch) using locked test-set evaluation, bootstrap CIs and
> Grad-CAM; served the best model via FastAPI/Gradio on Hugging Face Spaces.
