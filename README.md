# 👁️ Deteksi Katarak dari Citra Fundus Retina

![CI](https://github.com/HioSlebeww/Projek-Katarak-Detection/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Klasifikasi **normal vs katarak** dari citra fundus retina
(data: kelas Normal & Cataract dari [AMDNet23](https://data.mendeley.com/datasets/yj35kjgrv3/1)). Proyek ini berawal dari skripsi
(*GLCM + Random Forest*, notebook Google Colab) dan dikembangkan menjadi pipeline ML yang
**reproducible, teruji, dan bisa dievaluasi dengan jujur**.

> ⚠️ **Disclaimer:** proyek ini untuk edukasi/riset, **bukan alat diagnosis medis**.

**🌐 Demo:** model + Grad-CAM berjalan **langsung di browser** (ONNX Runtime Web), dan gambar tidak
dikirim ke server. Setelah GitHub Pages diaktifkan, alamatnya
`https://hioslebeww.github.io/Projek-Katarak-Detection/` (cara deploy: [DEPLOY §4](docs/DEPLOY.md)).

## Hasil

Dataset ternyata **terkonfundasi sumber**, jadi setiap model dievaluasi dengan beberapa protokol
(detail: [docs/FINDINGS.md](docs/FINDINGS.md)). Protokol **D** (latih di sumber lain, uji di
sumber yang tidak pernah dilihat) adalah ujian paling jujur untuk generalisasi.

| Tahap | Akurasi split asli (A) | CV bersih per pasien (B) | Satu sumber (C) | **Lintas sumber (D): acc / sensitivity** |
|---|---|---|---|---|
| Skripsi: GLCM 4 fitur + RF | 94,5% | 95,3% | 90,3% | 83,3% / **73,8%** |
| GLCM 42 fitur + RF | 98,0% | 98,6% | 99,0% | 84,4% / **76,0%** |
| **v2: split per pasien + harmonisasi lintas sumber** (42 fitur + RF) | 98,6% | 98,4% | 98,5% | **98,5% / 97,4%** |
| v2 final: RF ter-tuning (nested CV) | – | 98,6% bal. acc [97,6–99,3] | – | 99,0% bal. acc / 98,0% |
| 🎯 **Test set terkunci** (140 gambar, pasien baru, dibuka satu kali) | **95,7%** [92,4–98,6] · sens. **97,1%** · spec. 94,4% · AUC **0,998** | | | |
| CNN EfficientNet-B0 (fine-tune, raw / harmonized) | valid 99,3% [97,8–100] | – | 100% | **99,7–100% / 99,5–100%** |
| CNN + masker lingkaran (dipilih dengan aturan pra-registrasi) | valid 99,3% | – | 100% | **100% / 100%** |
| 🎯 **CNN, test terkunci** (140 gambar yang sama, [Model Card CNN](docs/MODEL_CARD_CNN.md)) | **100%** (140/140, CI exact ≥ 97,4%) · sens. **100%** · spec. **100%** · semua 6 error GLCM terselesaikan | | | |

> 🔎 **Cerita proyek dalam 4 langkah:**
> 1. **Audit:** kelas bisa ditebak **93,7%** hanya dari metadata file. AMDNet23 menyusun tiap kelas
>    dari dataset sumber berbeda. Ditemukan pula 23 salinan dan 37 pasien bocor antar split.
>    Pada sumber baru, **1 dari 4 katarak terlewat**.
> 2. **Mitigasi:** split ulang per pasien + **harmonisasi** (crop → 224 px → JPEG q75) membuat
>    semua sumber "terlihat" sama. Sensitivity lintas sumber naik **74–76% → 97%**.
> 3. **Pemilihan model yang jujur:** 6 model dibandingkan dengan nested CV per pasien + CI
>    bootstrap. Selisihnya hanya ±1 poin, jadi **preprocessing jauh lebih menentukan daripada
>    pilihan algoritma**. Test set dibuka **satu kali** di akhir: **95,7% akurasi, 97,1%
>    sensitivity**. Angka ini mirip angka skripsi, tetapi kini bebas kebocoran dan tahan lintas
>    sumber. Detail & keterbatasan: [Model Card](docs/MODEL_CARD.md).
> 4. **Deep learning + explainability:** EfficientNet-B0 mencapai lintas sumber 100%, bahkan tanpa
>    harmonisasi. Grad-CAM memunculkan kecurigaan shortcut ("notch" di tepi masker kamera), lalu
>    diuji dengan audit dan **ablation pra-registrasi**: tepi masker ternyata penanda *sumber*, bukan
>    kelas. Masker lingkaran mengurangi informasi sumber tanpa mengorbankan performa. Test terkunci:
>    **140/140** (CI ≥ 97,4%), dan keenam error GLCM terselesaikan. Batasannya: test berasal dari
>    sumber yang sama dan validasi eksternal belum ada ([Model Card CNN](docs/MODEL_CARD_CNN.md)).
> 5. **Serving:** `katarak serve` menjalankan REST API (FastAPI) + demo Gradio dengan Grad-CAM,
>    pemeriksaan input, dan Docker CPU. Latency **152 ms/gambar** di 2 vCPU (GLCM: 82 ms). Model
>    tetap "yakin" pada gambar acak, jadi API memberi peringatan bila input tidak tampak seperti
>    fundus. Versi **statis untuk GitHub Pages** menjalankan model di browser: Grad-CAM dihitung
>    di dalam graph ONNX (untuk EfficientNet, Grad-CAM = CAM), dan preprocessing di-port ke
>    JavaScript serta diuji identik dengan OpenCV ([DEPLOY](docs/DEPLOY.md)).

## Pipeline

```
gambar fundus ─► [crop ROI] ─► resize ─► grayscale ─► [CLAHE] ─► GLCM (d, θ, level)
              ─► fitur tekstur ─► scikit-learn Pipeline (scaler? + model) ─► normal / katarak
```

Semuanya diatur lewat satu file YAML di `configs/`. `baseline_glcm_rf.yaml` mereproduksi
notebook skripsi **persis** (diverifikasi oleh `tests/test_features.py::test_baseline_matches_notebook`).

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
Dockerfile          image CPU untuk API + demo (kompatibel HF Spaces) → docs/DEPLOY.md
web/                demo statis GitHub Pages: ONNX Runtime Web + preprocessing JavaScript
scripts/            build_web.sh (ekspor ONNX + vendor runtime → _site/)
tests/              unit & integration test (dataset sintetis, tanpa data asli)
docs/FINDINGS.md    analisis bias dataset & evaluasi terkontrol
docs/ROADMAP.md     rencana pengembangan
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
([DEPLOY](docs/DEPLOY.md); termasuk demo statis di browser untuk GitHub Pages).

## Lisensi

Kode: MIT © HioSlebeww. Dataset **tidak** didistribusikan di repo ini dan mengikuti lisensi
sumber aslinya (AMDNet23, Mendeley Data; lisensi belum terverifikasi, lihat [data/README.md](data/README.md)).
