# 👁️ Deteksi Katarak dari Citra Fundus Retina

![CI](https://github.com/HioSlebeww/Projek-Katarak-Detection/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Klasifikasi **normal vs katarak** dari citra fundus retina. Proyek ini berawal dari skripsi
(*GLCM + Random Forest*, notebook Google Colab) dan dikembangkan menjadi pipeline ML yang
**reproducible, teruji, dan bisa dievaluasi dengan jujur**.

> ⚠️ **Disclaimer:** proyek ini untuk edukasi/riset, **bukan alat diagnosis medis**.

## Hasil

| Model | Fitur | Data evaluasi | Akurasi | Presisi | Recall | F1 |
|---|---|---|---|---|---|---|
| GLCM + Random Forest (baseline skripsi) | 4 | valid (n=201) | 94,53% | 94,95% | 94,00% | 94,47% |
| GLCM+ (crop ROI, CLAHE, multi-jarak/sudut) + RF | 42 | – | *Fase 2* | | | |
| CNN transfer learning + Grad-CAM | – | – | *Fase 3* | | | |

Confusion matrix baseline (valid): TN=96, FP=5, FN=6, TP=94.

> 🔎 **Catatan validitas:** gambar normal dan katarak kemungkinan berasal dari **sumber berbeda**
> (pola nama file dan resolusinya berbeda). Model bisa saja mempelajari *sumber gambar*, bukan
> kataraknya. Hal ini diuji dengan `katarak audit` (lihat di bawah) sebelum angka di atas
> diklaim lebih jauh.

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
katarak predict -m artifacts/baseline_glcm_rf/model.joblib path/ke/gambar.jpg
katarak evaluate -m artifacts/baseline_glcm_rf/model.joblib -d data/raw/valid
```

### Menjalankan di Google Colab (dataset di Google Drive)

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
  kelas bisa ditebak tanpa melihat isi gambar → indikasi bias sumber data.

## Struktur Proyek

```
configs/            konfigurasi eksperimen (YAML)
src/katarak/        package: data, preprocessing, features, models, train, inference, audit, cli
tests/              unit & integration test (dataset sintetis, tanpa data asli)
docs/ROADMAP.md     rencana pengembangan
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
