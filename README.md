# 👁️ Deteksi Katarak dari Citra Fundus Retina

[![CI](https://github.com/HioSlebeww/Projek-Katarak-Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/HioSlebeww/Projek-Katarak-Detection/actions/workflows/ci.yml)
[![Demo](https://github.com/HioSlebeww/Projek-Katarak-Detection/actions/workflows/pages.yml/badge.svg)](https://hioslebeww.github.io/Projek-Katarak-Detection/)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--B0-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)

Klasifikasi **normal vs katarak** dari foto fundus retina. Proyek ini berawal dari skripsi
(*GLCM + Random Forest*, akurasi 94,5% di satu notebook Colab) lalu dikembangkan menjadi pipeline ML
yang **teruji, reproducible, dan dievaluasi dengan jujur**. Perjalanannya: audit dataset, perbaikan
bias, CNN + Grad-CAM, sampai demo yang berjalan di browser.

### 🌐 [Coba demo langsung →](https://hioslebeww.github.io/Projek-Katarak-Detection/)

<a href="https://hioslebeww.github.io/Projek-Katarak-Detection/"><img src="docs/assets/demo.gif" width="760" alt="Demo: pilih foto fundus, model memberi prediksi dan peta Grad-CAM di browser"></a>

Model (EfficientNet-B0, ONNX) dan Grad-CAM berjalan **di perangkat pengguna** lewat WebAssembly;
foto tidak diunggah ke server. Contoh di GIF adalah gambar **buatan**. Foto dataset tidak
dipublikasikan ulang karena lisensinya belum jelas. Contoh kedua ("bukan fundus") memperlihatkan
pemeriksaan input yang memperingatkan bila gambar bukan foto fundus.

Ingin men-deploy sendiri (gratis)? Ikuti [tutorial deploy](docs/TUTORIAL_DEPLOY.md): GitHub Pages
dan Hugging Face Spaces (REST API + demo Gradio), langkah demi langkah lewat browser.

> ⚠️ **Disclaimer:** proyek ini untuk edukasi/riset, **bukan alat diagnosis medis**.

## ✨ Sorotan

- 🔍 **Menemukan masalah yang tidak terlihat dari akurasi.** Audit dataset menunjukkan kelas bisa
  ditebak **93,7% hanya dari metadata file**, karena tiap kelas disusun dari dataset sumber
  berbeda. Ditemukan juga 23 duplikat dan 37 pasien bocor antar split. Pada sumber yang belum
  pernah dilihat, model skripsi **melewatkan 1 dari 4 katarak**.
- 🛠️ **Memperbaikinya, bukan hanya melaporkannya.** Split ulang per pasien + harmonisasi lintas
  sumber menaikkan sensitivity lintas sumber **74% → 97%**.
- 📏 **Evaluasi yang bisa dipercaya.** Nested CV per pasien, CI bootstrap & exact, 5 protokol
  bias, aturan pemilihan model ditulis **sebelum** eksperimen, dan test set **dikunci** lalu dibuka
  satu kali.
- 🧠 **Deep learning + explainability.** EfficientNet-B0 mencapai **140/140** di test terkunci
  (CI 95% ≥ 97,4%; McNemar vs GLCM p = 0,031). Grad-CAM memunculkan kecurigaan *shortcut*, yang
  kemudian diuji dengan audit dan ablation.
- 🚀 **Sampai ke produk.** REST API (FastAPI) + Gradio + Docker (152 ms/gambar di 2 vCPU), dan demo
  statis di GitHub Pages: Grad-CAM ditanam di graph ONNX, preprocessing di-port ke JavaScript
  (selisih maks. 1 level piksel vs OpenCV). CI/CD membangun demo dan merilis model otomatis.

<details>
<summary><b>🇬🇧 English summary</b></summary>

Binary cataract detection from retinal fundus photos, grown from an undergraduate thesis
(GLCM + Random Forest, 94.5% accuracy) into a tested, config-driven ML project.

- **Dataset audit:** the class was predictable at 93.7% from file metadata alone. Each class came
  from different source datasets, and there were duplicate and patient leakage. Under cross-source
  evaluation the thesis model's sensitivity dropped to **74%**.
- **Fix:** patient-level re-splitting + cross-source image harmonization raised cross-source
  sensitivity to **97%**. Models were selected with nested patient-grouped CV and bootstrap CIs, and
  the locked test set was opened once (GLCM+RF: 95.7% accuracy, 97.1% sensitivity, AUC 0.998).
- **Deep learning + XAI:** fine-tuned EfficientNet-B0 scored **140/140** on the locked test (exact
  95% CI ≥ 97.4%), fixing all 6 classical-model errors (McNemar p = 0.031). Grad-CAM suggested a
  camera-mask shortcut, which was tested with an audit and a pre-registered ablation.
- **Serving:** FastAPI + Gradio + Docker (CPU, 152 ms/image), plus an in-browser demo (ONNX Runtime
  Web, Grad-CAM inside the ONNX graph, preprocessing ported to JS and tested against OpenCV) deployed
  to GitHub Pages by CI.
- **Limits:** same-source test set, no external validation, uncalibrated probabilities.

</details>

## 📊 Hasil

### 1. Akurasi tinggi belum tentu generalisasi

AMDNet23 menyusun kelas *Normal* dan *Cataract* dari dataset sumber yang berbeda. Akibatnya, model
bisa "lulus" hanya dengan mengenali **sumber foto**. Protokol **D** menguji hal itu: model dilatih
tanpa sumber ODIR, lalu diuji pada ODIR (satu-satunya sumber yang punya kedua kelas).

<img src="docs/assets/fig_cross_source.png" width="760" alt="Sensitivity lintas sumber naik dari 73,8% (skripsi) ke 97,4% (v2) dan 100% (CNN)">

| Tahap | Akurasi split asli (A) | CV bersih per pasien (B) | Satu sumber (C) | **Lintas sumber (D): acc / sensitivity** |
|---|---|---|---|---|
| Skripsi: GLCM 4 fitur + RF | 94,5% | 95,3% | 90,3% | 83,3% / **73,8%** |
| GLCM 42 fitur + RF | 98,0% | 98,6% | 99,0% | 84,4% / **76,0%** |
| **v2: split per pasien + harmonisasi lintas sumber** (42 fitur + RF) | 98,6% | 98,4% | 98,5% | **98,5% / 97,4%** |
| v2 final: RF ter-tuning (nested CV) | – | 98,6% bal. acc [97,6–99,3] | – | 99,0% bal. acc / 98,0% |
| CNN EfficientNet-B0 (fine-tune, raw / harmonized) | valid 99,3% [97,8–100] | – | 100% | **99,7–100% / 99,5–100%** |
| CNN + masker lingkaran (dipilih dengan aturan pra-registrasi) | valid 99,3% | – | 100% | **100% / 100%** |

Detail protokol A–E dan analisisnya: [docs/FINDINGS.md](docs/FINDINGS.md).

### 2. Test set terkunci: 140 gambar dari pasien baru, dibuka satu kali

<img src="docs/assets/fig_locked_test.png" width="680" alt="Confusion matrix test terkunci: GLCM 134/140, CNN 140/140">

| Model | Akurasi | Sensitivity | Specificity | ROC-AUC |
|---|---|---|---|---|
| GLCM + RF (v2_final, [Model Card](docs/MODEL_CARD.md)) | 95,7% [92,4–98,6]* | 97,1% | 94,4% | 0,998 |
| **CNN EfficientNet-B0 + masker** ([Model Card CNN](docs/MODEL_CARD_CNN.md)) | **100%** (CI exact ≥ 97,4%) | **100%** | **100%** | 1,000 |

\* CI bootstrap per pasien; grafik di atas memakai CI exact (Clopper-Pearson) untuk kedua model.
Model CNN dipilih **tanpa** melihat test (aturan ditulis sebelumnya, dievaluasi di data dev).
Perbandingan kedua model di test bersifat deskriptif karena test sudah dibuka dua kali.

### 3. Apakah model benar-benar melihat katarak?

Pada sebagian foto katarak, Grad-CAM model awal sering "panas" di **notch**, yaitu tonjolan kecil
masker kamera di tepi lingkaran fundus. Satu-satunya error di data validasi juga punya notch. Dari
situ muncul hipotesis *shortcut*: model mengenali kamera, bukan katarak. Hipotesis ini **diuji**,
tidak langsung dipercaya:

<img src="docs/assets/fig_shortcut.png" width="860" alt="Masker lingkaran menurunkan informasi sumber di embedding (0,956→0,920); notch tidak memprediksi kelas (AUC 0,55); Grad-CAM katarak menyebar">

- **Audit notch (838 gambar train + valid):** notch hanya memprediksi kelas dengan AUC **0,55**
  (hampir acak). Notch adalah penanda *sumber/kamera*, bukan kelas.
- **Ablation pra-registrasi** (satu-satunya perbedaan: masker lingkaran yang membuang tepi kamera):
  informasi sumber di embedding turun (probe AUC 0,956 → 0,920 setelah fine-tune; 0,998 → 0,964
  bahkan di embedding ImageNet) **tanpa** mengorbankan performa, jadi model bermasker yang dipilih.
  Error validasi tadi **tetap salah** walau notch-nya dihapus, sehingga hipotesis "notch penyebab
  error" terbantah. Gambarnya buram dan beresolusi rendah.
- **Membaca Grad-CAM dengan benar:** prediksi *normal* fokus pada diskus optik, makula, dan pembuluh
  darah. Prediksi *katarak* menyebar, termasuk ke luar retina (34% massa CAM vs 1% untuk normal).
  Setelah dimasker, sudut gambar bernilai nol untuk semua foto, tetapi CAM katarak tetap panas di
  sana. Artinya itu fitur **global** (seluruh foto berkabut), bukan piksel sudut. Peta ini **tidak**
  menunjukkan "lokasi katarak".

Grafik di README dibuat ulang dari laporan JSON di `reports/` dengan `python scripts/make_figures.py`
(hanya angka agregat, tanpa foto pasien).

## 🏗️ Arsitektur

```mermaid
flowchart TB
    subgraph DATA["1 · Data & audit"]
        direction LR
        A["AMDNet23<br/>Normal + Cataract"] --> B["katarak audit<br/>duplikat, kebocoran pasien,<br/>shortcut metadata"]
        B --> C["make-splits<br/>dedup, split per pasien,<br/>test dikunci"]
    end
    subgraph TRAIN["2 · Training & evaluasi (Colab GPU)"]
        direction LR
        D["GLCM + RF<br/>nested CV"] --> F["protokol bias A–E<br/>+ CI bootstrap"]
        E["EfficientNet-B0<br/>+ masker lingkaran"] --> F
        E --> G["Grad-CAM<br/>+ audit shortcut"]
        F --> H{{"aturan pemilihan<br/>pra-registrasi"}}
        G --> H
        H --> T["test terkunci<br/>dibuka 1×"]
    end
    subgraph SERVE["3 · Serving & deploy (GitHub Actions)"]
        direction LR
        M[("model.pt<br/>GitHub Release<br/>+ SHA-256")] --> API["FastAPI + Gradio<br/>Docker CPU"]
        M --> X["ekspor ONNX<br/>Grad-CAM di graph"]
        X --> W["GitHub Pages<br/>ONNX Runtime Web<br/>+ preprocessing JS"]
    end
    DATA --> TRAIN --> SERVE
```

Preprocessing yang sama (crop ROI → masker lingkaran → resize 224 px → JPEG q75) dipakai di
training, API, dan browser. Versi JavaScript diuji terhadap OpenCV di CI. GitHub Actions
menjalankan lint + 62 test (Python 3.10 & 3.12, torch CPU, smoke test Docker), lalu membangun dan
men-deploy demo Pages dengan model dari Release yang diverifikasi checksum-nya.

## ⚠️ Keterbatasan

- **Belum ada validasi eksternal.** Test berasal dari sumber yang sama dengan training. Performa di
  kamera/rumah sakit lain belum diketahui. 100% di 140 gambar berarti akurasi ≥ 97,4% (CI 95%),
  bukan model sempurna.
- **Data terseleksi kualitas.** AMDNet23 menyaring gambar buruk dan banyak katarak yang jelas.
  Katarak ringan dan foto buram kemungkinan lebih sulit.
- **Probabilitas belum dikalibrasi** (output sangat yakin), dan hanya biner (tanpa grading
  keparahan atau penyakit lain).
- **Bukan detektor out-of-distribution.** Gambar biru polos tetap diprediksi "katarak" (p = 0,98).
  Demo/API memberi peringatan heuristik bila input tidak tampak seperti fundus.
- **Lisensi dataset belum terverifikasi**, sehingga foto tidak didistribusikan. Bobot model dirilis
  untuk keperluan demo/riset.

Rincian: [Model Card CNN](docs/MODEL_CARD_CNN.md) · [Model Card GLCM](docs/MODEL_CARD.md).

## Mulai Cepat

```bash
git clone https://github.com/HioSlebeww/Projek-Katarak-Detection.git
cd Projek-Katarak-Detection
pip install -e ".[dev]"

# letakkan dataset di data/raw/{train,valid}/{normal,cataract}  (lihat data/README.md)
katarak audit -c configs/baseline_glcm_rf.yaml        # cek leakage & bias sumber data
katarak train -c configs/baseline_glcm_rf.yaml        # reproduksi hasil skripsi
katarak train -c configs/glcm_rf_improved.yaml        # eksperimen fitur yang lebih kaya
katarak bias-report artifacts/baseline_glcm_rf artifacts/glcm_rf_improved \
    --metadata artifacts/audit/image_metadata.csv   # evaluasi terkontrol bias (protokol A–E)

# Dataset bersih v2 (dedup, split per pasien, test terkunci) + harmonisasi lintas sumber
katarak make-splits -c configs/baseline_glcm_rf.yaml -o data/splits/v2.csv   # sudah tersedia di repo
katarak train -c configs/v2_harmonized_noblur.yaml   # test set TIDAK dievaluasi
katarak compare artifacts/v2_harmonized_noblur       # 6 model, nested CV per pasien + CI bootstrap
katarak train -c configs/v2_final.yaml --eval-test   # evaluasi akhir test set, SATU KALI

# Fase 3: CNN + Grad-CAM (pip install -e ".[deep]"; GPU disarankan → notebooks/colab_v3_cnn.ipynb)
katarak cnn-train -c configs/v3_cnn_harmonized.yaml          # fine-tune, evaluasi valid
katarak cnn-protocols -c configs/v3_cnn_harmonized.yaml      # protokol bias C/D/E
katarak gradcam -m artifacts/v3_cnn_harmonized/model.pt      # Grad-CAM + perhatian di luar retina
katarak rim-audit --data-root data/raw                       # audit "notch" tepi masker (train+valid)
katarak cnn-evaluate -m artifacts/v3_cnn_masked/model.pt --split test --eval-test  # test, SATU KALI

# Fase 4: demo web + REST API (pip install -e ".[serve]") → docs/DEPLOY.md
katarak serve --model artifacts/v3_cnn_masked/model.pt     # http://localhost:7860 · /docs
katarak benchmark --cnn artifacts/v3_cnn_masked/model.pt --glcm artifacts/v2_final/model.joblib
./scripts/build_web.sh artifacts/v3_cnn_masked/model.pt    # demo statis (browser) → _site/
katarak predict -m artifacts/baseline_glcm_rf/model.joblib path/ke/gambar.jpg
katarak evaluate -m artifacts/baseline_glcm_rf/model.joblib -d data/raw/valid
```

### Menjalankan di Google Colab (dataset di Google Drive)

Eksperimen v2 lengkap: buka [`notebooks/colab_v2_experiments.ipynb`](notebooks/colab_v2_experiments.ipynb)
di Colab lalu *Run all*. Evaluasi akhir test set:
[`notebooks/colab_v2_final_test.ipynb`](notebooks/colab_v2_final_test.ipynb). Notebook skripsi asli:
[`notebooks/skripsi_original_glcm_rf.ipynb`](notebooks/skripsi_original_glcm_rf.ipynb). Atau secara manual:

```python
from google.colab import drive
drive.mount('/content/drive')
!git clone https://github.com/HioSlebeww/Projek-Katarak-Detection.git
%cd Projek-Katarak-Detection
!pip install -q -e .
!katarak audit -c configs/baseline_glcm_rf.yaml --data-root /content/drive/MyDrive/datasets
!katarak train -c configs/baseline_glcm_rf.yaml --data-root /content/drive/MyDrive/datasets
```

## Output Eksperimen

Setiap `katarak train` menghasilkan `artifacts/<experiment_name>/`:

| File | Isi |
|---|---|
| `model.joblib` | Pipeline + nama fitur + config + versi library |
| `metrics.json` | Metrik train/valid/test + **5-fold CV** (mean ± std) + CI 95% bootstrap per pasien + akurasi per sumber |
| `confusion_matrix_valid.png` | Confusion matrix |
| `predictions_valid.csv` | Prediksi & probabilitas per gambar (untuk analisis error) |
| `feature_importance.csv` | Kepentingan tiap fitur GLCM |
| `features_*.csv`, `config.yaml` | Fitur hasil ekstraksi & config yang dipakai |

Metrik yang dilaporkan: akurasi, presisi, **sensitivity**, **specificity**, F1, ROC-AUC.

## Audit Dataset

`katarak audit` menghasilkan `artifacts/audit/audit_report.md` yang berisi:

- duplikat persis (MD5) & near-duplicate (dHash) **lintas split** → deteksi data leakage;
- statistik resolusi, ukuran file, format, dan rasio latar hitam per kelas;
- **uji shortcut**: classifier yang *hanya* melihat metadata file. Jika akurasinya tinggi,
  kelas bisa ditebak tanpa melihat isi gambar → indikasi bias sumber data;
- dugaan sumber dataset dari pola nama file, file salinan manual, dan pasien yang bocor antar split.

`katarak bias-report` lalu mengevaluasi ulang model dengan 5 protokol: split asli, CV bersih per
pasien, **satu sumber saja**, **lintas sumber**, dan *probe* (seberapa mudah fitur menebak sumber).

## Struktur Proyek

```
configs/            konfigurasi eksperimen (YAML); v2_* = dataset bersih + harmonisasi
data/splits/        manifest split v2 (path relatif, tanpa gambar)
notebooks/          notebook skripsi asli + notebook Colab v2, evaluasi akhir, v3 (CNN), v3_final
src/katarak/        package: data, preprocessing, features, models, train, inference,
                    audit, sources, bias, splits, compare, cli
src/katarak/deep/   Fase 3: data, models, engine (training), gradcam, experiment, predictor
src/katarak/serving/ Fase 4: REST API (FastAPI), demo Gradio, unduh model + verifikasi SHA
Dockerfile          image CPU untuk API + demo (dari source lokal) → docs/DEPLOY.md
deploy/hf_space/    README + Dockerfile siap pakai untuk Hugging Face Space (kode & model dari GitHub)
web/                demo statis GitHub Pages: ONNX Runtime Web + preprocessing JavaScript
scripts/            build_web.sh (ekspor ONNX + vendor runtime → _site/), make_figures.py (grafik README)
tests/              unit & integration test (dataset sintetis, tanpa data asli)
docs/FINDINGS.md    analisis bias dataset & evaluasi terkontrol
docs/ROADMAP.md     rencana pengembangan
docs/TUTORIAL_DEPLOY.md  tutorial deploy gratis (GitHub Pages, Hugging Face Spaces, lokal)
docs/PORTFOLIO.md   poin CV, draf artikel LinkedIn, bahan wawancara
docs/assets/        GIF demo & grafik README (dibuat dari reports/, tanpa foto pasien)
reports/            laporan hasil run pada dataset asli (agregat, tanpa gambar)
data/               dataset (tidak di-commit)
artifacts/          hasil eksperimen (tidak di-commit)
```

## Pengembangan

```bash
make lint   # ruff
make test   # pytest
```

CI GitHub Actions menjalankan lint + test di Python 3.10 & 3.12, test CNN + serving dengan torch
CPU, serta build dan smoke test image Docker pada setiap push/PR.

## Roadmap

Lihat [docs/ROADMAP.md](docs/ROADMAP.md). Ringkasnya: evaluasi yang ketat & audit bias →
perbandingan model klasik ✅ (test terkunci, [Model Card](docs/MODEL_CARD.md)) → CNN transfer
learning + Grad-CAM ✅ ([Model Card CNN](docs/MODEL_CARD_CNN.md)) → demo web + REST API ✅
([DEPLOY](docs/DEPLOY.md); termasuk demo statis di browser untuk GitHub Pages) → dokumentasi &
portofolio ✅. Langkah ilmiah berikutnya yang paling bernilai: **validasi eksternal** pada dataset
fundus lain dengan lisensi jelas.

## Lisensi

Kode: MIT © HioSlebeww. Dataset **tidak** didistribusikan di repo ini dan mengikuti lisensi
sumber aslinya (AMDNet23, Mendeley Data; lisensi belum terverifikasi, lihat [data/README.md](data/README.md)).
