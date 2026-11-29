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
- [x] Kelas **Normal** & **Cataract** keduanya dari AMDNet23 (dikonfirmasi)
- [x] Notebook skripsi asli di `notebooks/` (output foto fundus dihapus karena lisensi dataset belum jelas)
- [ ] Verifikasi lisensi dataset di halaman Mendeley (sampai saat itu gambar tidak didistribusikan)
- [ ] (Opsional) simpan notebook skripsi di `notebooks/01_baseline_glcm_rf.ipynb`

### ✅ Fase 1 — Refactor Notebook → Package Python
- [x] `src/katarak/`: `data`, `preprocessing`, `features`, `models`, `metrics`, `train`, `inference`, `cli`
- [x] Config YAML; `configs/baseline_glcm_rf.yaml` = reproduksi persis skripsi (dibuktikan dengan test)
- [x] CLI: `katarak train | evaluate | predict | audit`
- [x] Artefak otomatis: model bundle, `metrics.json`, confusion matrix, prediksi per gambar, feature importance
- [x] Cache fitur (eksperimen berikutnya instan), ekstraksi paralel, gambar rusak dilewati dengan aman
- [x] Test pytest + CI GitHub Actions (ruff + pytest, Python 3.10 & 3.12)

### ✅ Fase 2 — Evaluasi yang Ketat & Data-Centric (inti selesai; sisa = opsional)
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
- [x] **Run v2 pada data asli** → harmonisasi menaikkan sensitivity lintas sumber 69–81% → 97%;
      blur tidak diperlukan (FINDINGS §5.1)
- [x] `katarak compare`: 6 model, **nested CV per pasien**, CI 95% bootstrap per pasien, uji lintas
      sumber → semua dalam ±1 poin; RF dipertahankan + di-tuning → `configs/v2_final.yaml`
- [x] Bootstrap CI + akurasi per sumber otomatis di `metrics.json` (valid/test)
- [x] **Evaluasi akhir test set terkunci** (sekali): akurasi 95,7% [92,4–98,6], sensitivity 97,1%,
      AUC 0,998 → FINDINGS §5.3 + `docs/MODEL_CARD.md`
- [ ] Threshold dari prediksi out-of-fold CV (target sensitivity), divalidasi di data eksternal baru
- [ ] **Data tambahan**: ODIR-5K penuh sebagai data utama satu sumber; sumber lain = test eksternal
- [ ] Ablation (catat di tabel, protokol C & D sebagai metrik utama):
  - [ ] ukuran gambar, level GLCM, jarak/sudut, agregasi
  - [ ] fitur tambahan: LBP, statistik orde pertama, ukuran ketajaman (variance of Laplacian)
- [x] Perbandingan model: RF, Extra Trees, SVM, Logistic Regression, kNN, HistGradientBoosting
- [x] Hyperparameter tuning (grid search) **di dalam CV per pasien** (nested)
- [x] Statistik: bootstrap CI per pasien · [ ] uji McNemar antar model (opsional)
- [ ] Interpretabilitas: SHAP; galeri gambar yang salah prediksi per sumber
- [ ] Tracking eksperimen: MLflow (atau tabel `results.csv` otomatis)

### ✅ Fase 3 — Deep Learning & Explainability ⭐
- [x] `katarak.deep`: PyTorch + torchvision (EfficientNet-B0 default; ResNet/MobileNet/ConvNeXt didukung),
      bobot ImageNet, AdamW + warmup-cosine, AMP, seed, cache gambar (Drive dibaca sekali)
- [x] Augmentasi, early stopping pada **potongan train per pasien** (valid & test tidak memengaruhi training)
- [x] `katarak cnn-protocols`: protokol **C/D/E yang sama** dengan GLCM; probe sumber pada embedding
      (ImageNet saja vs setelah fine-tuning)
- [x] `katarak gradcam`: galeri + **metrik kuantitatif massa perhatian di luar retina**
- [x] Config `v3_cnn_raw` vs `v3_cnn_harmonized` + `notebooks/colab_v3_cnn.ipynb` (GPU T4)
- [x] Run v3 di Colab: CNN valid 99,3%, protokol D 99,7–100% (tanpa harmonisasi pun), probe sumber
      embedding 0,95–1,0; Grad-CAM: fokus diskus/pembuluh (normal), difus ke tepi (katarak) → FINDINGS §6
- [x] Hipotesis shortcut "notch" dari Grad-CAM → `katarak rim-audit`, config `v3_cnn_masked`
      (masker lingkaran), aturan seleksi **pra-registrasi**, `katarak cnn-evaluate` (test tanpa latih ulang)
- [x] Run `colab_v3_final.ipynb`: tepi masker = penanda *sumber*, bukan kelas (AUC 0,55); masker
      lingkaran menurunkan probe sumber 0,956 → 0,920 tanpa menurunkan performa → `v3_cnn_masked` terpilih
- [x] **Test terkunci CNN: 140/140** (CI exact ≥ 97,4%), keenam error GLCM terselesaikan (McNemar
      p = 0,031, deskriptif) → FINDINGS §6.4 + [`MODEL_CARD_CNN.md`](MODEL_CARD_CNN.md)
- [ ] (Opsional) GLCM + embedding CNN digabung; kalibrasi probabilitas (reliability diagram)
- [ ] (Opsional) uji generalisasi pada dataset eksternal; ekstensi **4 kelas AMDNet23** (Normal, Diabetes, AMD, Cataract)
- [x] Tabel perbandingan akhir: akurasi, sensitivity, specificity, ROC-AUC, ukuran model, latency
      (test terkunci, n = 140; latency CPU 2 vCPU, end-to-end, gambar 1024 px):

  | Model | Akurasi | Sens. | Spec. | AUC | Ukuran | Latency p50 |
  |---|---|---|---|---|---|---|
  | GLCM 42 fitur + RF (`v2_final`) | 95,7% | 97,1% | 94,4% | 0,998 | 0,4 MB | 82 ms |
  | EfficientNet-B0 + masker (`v3_cnn_masked`) | 100% | 100% | 100% | 1,000 | 16,3 MB | 152 ms (255 ms + Grad-CAM) |

### ✅ Fase 4 — Serving Minimal (bukti produksi, gaya MLE) → [`DEPLOY.md`](DEPLOY.md)
- [x] FastAPI `POST /predict` (+ Grad-CAM opsional), `GET /health`, `GET /model`, Swagger `/docs`;
      validasi upload (400/413/415), 503 jika model belum ada → `katarak serve`
- [x] `CNNPredictor`: preprocessing dibaca dari bundle `model.pt` (diuji identik dengan jalur training)
- [x] Demo **Gradio** di proses yang sama (upload → prediksi + probabilitas + Grad-CAM + disclaimer,
      zona "tidak yakin" 0,2–0,8, cara membaca Grad-CAM)
- [x] **Pemeriksaan input** heuristik (`quality.py`): gambar bukan fundus diberi peringatan, karena
      model tetap yakin pada gambar acak (gambar biru polos → "katarak" p = 0,98)
- [x] Model diunduh dari URL + verifikasi SHA-256 (`KATARAK_MODEL_URL`/`_SHA256`), tidak di-commit
- [x] Dockerfile (torch CPU, UID 1000, HEALTHCHECK) + metadata HF Space (`deploy/hf_space/`)
- [x] **Demo statis GitHub Pages** (`web/`): ONNX Runtime Web (WASM), inferensi di browser, gambar
      tidak dikirim ke server. Grad-CAM di dalam graph ONNX (Grad-CAM = CAM untuk GAP + Linear,
      paritas 4×10⁻⁵). Preprocessing di-port ke JS dan diuji identik dengan OpenCV. Uji end-to-end
      di Chromium cocok dengan Python (selisih < 0,001). Workflow `pages.yml`
- [x] CI: job test CNN/serving (torch CPU) + build & smoke test Docker
- [x] Benchmark latency CPU GLCM vs CNN → `katarak benchmark`, tabel di Fase 3 & DEPLOY.md
- [x] Export ONNX (`katarak export-onnx`), model + Grad-CAM, paritas dicek otomatis
- [x] **Rilis `model.pt`** (GitHub Release `model-v3-cnn-masked`, dibuat otomatis oleh workflow dengan
      verifikasi SHA-256) + **Pages aktif**: https://hioslebeww.github.io/Projek-Katarak-Detection/
- [ ] (Opsional) deploy Hugging Face Space (API + Gradio), lihat DEPLOY §5
- [ ] (Opsional) kuantisasi INT8 (model web 16,6 MB → ±4 MB) & bandingkan akurasi/latency

### ✅ Fase 5 — Dokumentasi & Presentasi
- [x] `docs/MODEL_CARD.md`: data, metrik + CI, keterbatasan, risiko bias, *intended use* (versi GLCM+RF)
- [x] README final: link demo, GIF demo, diagram arsitektur (Mermaid), grafik hasil, analisis
      Grad-CAM/shortcut, *Keterbatasan*, ringkasan bahasa Inggris. Grafik dibuat ulang dari
      `reports/` lewat `scripts/make_figures.py` (tanpa foto pasien, diuji di CI)
- [x] [`PORTFOLIO.md`](PORTFOLIO.md): poin CV (EN/ID), post LinkedIn (ID/EN), draf artikel
      *"Akurasi 95%, tapi apakah modelnya benar-benar melihat katarak?"*, bahan wawancara
- [ ] Pin repo di GitHub, isi *About*/topics, update CV & LinkedIn (checklist di PORTFOLIO.md §5)

---

## 3. Urutan Kerja Berikutnya (konkret)

1. ✅ Fase 0–5 selesai: pipeline, evaluasi bebas bias, CNN + Grad-CAM, serving, demo online
   (https://hioslebeww.github.io/Projek-Katarak-Detection/), README & bahan portofolio.
2. **Langkah ilmiah paling bernilai:** validasi eksternal pada dataset fundus lain (kamera berbeda,
   lisensi jelas). Ini menjawab keterbatasan utama, karena test sekarang berasal dari sumber yang sama.
3. Opsional: kalibrasi probabilitas (output CNN sangat yakin), kuantisasi INT8 model web, deploy
   HF Space, deteksi OOD yang lebih baik daripada heuristik.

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

Versi yang lebih ringkas (EN/ID) + post LinkedIn + draf artikel: [PORTFOLIO.md](PORTFOLIO.md).

> **Cataract Detection from Fundus Images** — Refactored a thesis notebook into a tested,
> config-driven ML package (Python, scikit-learn, OpenCV, CI). Built a dataset audit tool that
> revealed source confounding (class predictable at 93.7% from file metadata alone), duplicate
> leakage and patient leakage; showed the reported 94.5% accuracy dropped to 83% (sensitivity 74%)
> under cross-source evaluation. Fixed it with patient-level re-splitting and cross-source image
> harmonization, raising cross-source sensitivity to 97%; selected models via nested patient-grouped
> CV with bootstrap CIs (6 models within ±1 pt → preprocessing mattered more than the algorithm);
> final locked test set: 95.7% accuracy, 97.1% sensitivity, ROC-AUC 0.998 on unseen patients.
> Fine-tuned EfficientNet-B0 (PyTorch) reached 100% cross-source accuracy; used Grad-CAM to form a
> shortcut hypothesis (camera-mask notch), tested it with a dataset audit and a pre-registered
> ablation (circle masking cut source information in embeddings, source-probe AUC 0.956→0.920, at no
> accuracy cost); locked test 140/140 (exact 95% CI ≥ 97.4%), fixing all 6 classical-model errors;
> documented limits (same-source test, no external validation) in model cards.
