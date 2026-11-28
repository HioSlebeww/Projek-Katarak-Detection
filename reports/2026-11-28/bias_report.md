# Laporan Evaluasi Terkontrol Bias

## Eksperimen `baseline_glcm_rf`

- Duplikat dibuang: **23**
- Pasien yang matanya ada di train **dan** valid: **37**

| Protokol | n | Akurasi | Sensitivity | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| A. Split asli (train→valid) | 201 | 94.5% | 94.0% | 95.0% | 94.5% | 0.978 |
| B. Bersih: dedup + CV per pasien | 978 | 95.3% | 95.0% | 95.6% | 95.2% | 0.988 |
| C. Satu sumber saja (odir), CV per pasien | 390 | 90.3% | 90.8% | 89.4% | 91.6% | 0.978 |
| D. Latih sumber lain → uji odir | 390 | 83.3% | 73.8% | 96.9% | 83.9% | 0.922 |

**E. Probe sumber** (menebak sumber gambar di dalam kelas yang sama):

- normal: `eyepacs` vs `odir` (n=498) → akurasi 87.1%, AUC 0.933
- cataract: `odir` vs `lowres_cataract` (n=398) → akurasi 97.2%, AUC 0.997

Akurasi per sumber pada valid (protokol A):

| Sumber | Kelas | n | Akurasi |
|---|---|---|---|
| cataract_series | cataract | 11 | 100.0% |
| eyepacs | normal | 69 | 95.7% |
| img_series | cataract | 9 | 100.0% |
| lowres_cataract | cataract | 28 | 100.0% |
| odir | cataract | 52 | 88.5% |
| odir | normal | 30 | 96.7% |
| other | normal | 2 | 50.0% |

## Eksperimen `glcm_rf_improved`

- Duplikat dibuang: **23**
- Pasien yang matanya ada di train **dan** valid: **37**

| Protokol | n | Akurasi | Sensitivity | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| A. Split asli (train→valid) | 201 | 98.0% | 100.0% | 96.0% | 98.0% | 0.987 |
| B. Bersih: dedup + CV per pasien | 978 | 98.6% | 98.7% | 98.4% | 98.5% | 0.997 |
| C. Satu sumber saja (odir), CV per pasien | 390 | 99.0% | 99.1% | 98.8% | 99.1% | 1.000 |
| D. Latih sumber lain → uji odir | 390 | 84.4% | 76.0% | 96.3% | 85.1% | 0.975 |

**E. Probe sumber** (menebak sumber gambar di dalam kelas yang sama):

- normal: `eyepacs` vs `odir` (n=498) → akurasi 90.0%, AUC 0.943
- cataract: `odir` vs `lowres_cataract` (n=398) → akurasi 98.7%, AUC 0.999

Akurasi per sumber pada valid (protokol A):

| Sumber | Kelas | n | Akurasi |
|---|---|---|---|
| cataract_series | cataract | 11 | 100.0% |
| eyepacs | normal | 69 | 95.7% |
| img_series | cataract | 9 | 100.0% |
| lowres_cataract | cataract | 28 | 100.0% |
| odir | cataract | 52 | 100.0% |
| odir | normal | 30 | 100.0% |
| other | normal | 2 | 50.0% |

## Komposisi sumber (setelah dedup)

| Sumber | cataract | normal |
|---|---|---|
| cataract_series | 36 | 0 |
| eyepacs | 0 | 337 |
| img_series | 44 | 0 |
| lowres_cataract | 169 | 0 |
| odir | 229 | 161 |
| other | 0 | 2 |
