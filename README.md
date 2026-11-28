# 👁️ Deteksi Katarak dari Citra Fundus Retina

![CI](https://github.com/HioSlebeww/Projek-Katarak-Detection/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Klasifikasi **normal vs katarak** dari citra fundus retina
(data: kelas Normal & Cataract dari [AMDNet23](https://data.mendeley.com/datasets/yj35kjgrv3/1)). Proyek ini berawal dari skripsi
(*GLCM + Random Forest*, notebook Google Colab) dan dikembangkan menjadi pipeline ML yang
**reproducible, teruji, dan bisa dievaluasi dengan jujur**.

> ⚠️ **Disclaimer:** proyek ini untuk edukasi/riset, **bukan alat diagnosis medis**.

## Hasil

Dievaluasi dengan beberapa protokol, karena dataset ternyata **terkonfundasi sumber**
(detail: [docs/FINDINGS.md](docs/FINDINGS.md)).

| Protokol | GLCM + RF baseline (4 fitur) | GLCM+ + RF (42 fitur) |
|---|---|---|
| A. Split asli train → valid *(angka skripsi)* | 94,5% acc · AUC 0,978 | 98,0% acc · AUC 0,987 |
| B. Dedup + CV per pasien | 95,3% · 0,988 | 98,6% · 0,997 |
| C. **Satu sumber (ODIR) saja**, CV per pasien | **90,3%** · 0,978 | **99,0%** · 1,000 |
| D. **Latih sumber lain → uji ODIR** | **83,3%** · sens. 73,8% | **84,4%** · sens. 76,0% |
| v2: dataset bersih + harmonisasi lintas sumber | *notebook siap, menunggu run* | |
| CNN transfer learning + Grad-CAM | *Fase 3* | |

> 🔎 **Temuan utama:** kelas bisa ditebak **93,7%** hanya dari metadata file (resolusi/ukuran),
> karena AMDNet23 menyusun tiap kelas dari kombinasi dataset sumber yang berbeda (~60% gambar
> berasal dari sumber yang hanya menyumbang satu kelas). Ditambah 23 salinan file
> dan 37 pasien yang bocor antar split. Model memang menangkap sinyal katarak yang nyata
> (protokol C), tetapi pada sumber baru **1 dari 4 katarak terlewat** (protokol D).
> Langkah mitigasi ada di [ROADMAP](docs/ROADMAP.md).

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
katarak train -c configs/v2_harmonized.yaml          # test set TIDAK dievaluasi
katarak train -c configs/v2_harmonized.yaml --eval-test   # hanya untuk evaluasi akhir
katarak predict -m artifacts/baseline_glcm_rf/model.joblib path/ke/gambar.jpg
katarak evaluate -m artifacts/baseline_glcm_rf/model.joblib -d data/raw/valid
```

### Menjalankan di Google Colab (dataset di Google Drive)

Eksperimen v2 lengkap: buka [`notebooks/colab_v2_experiments.ipynb`](notebooks/colab_v2_experiments.ipynb)
di Colab lalu *Run all*. Atau secara manual:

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
| `metrics.json` | Metrik train/valid/test + **5-fold CV** (mean ± std) |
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
notebooks/          notebook Colab untuk menjalankan eksperimen
src/katarak/        package: data, preprocessing, features, models, train, inference,
                    audit, sources, bias, splits, cli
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

CI GitHub Actions menjalankan lint + test di Python 3.10 & 3.12 pada setiap push/PR.

## Roadmap

Lihat [docs/ROADMAP.md](docs/ROADMAP.md). Ringkasnya: evaluasi yang ketat & audit bias →
perbandingan model klasik → CNN transfer learning + Grad-CAM → demo web & model card.

## Lisensi

MIT. Dataset mengikuti lisensi dari sumber aslinya.
