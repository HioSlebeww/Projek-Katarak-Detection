# Laporan Evaluasi Terkontrol Bias

## Ringkasan antar eksperimen

| Eksperimen | A. train→valid | B. bersih | C. satu sumber | D. lintas sumber (acc / sens) | E. probe AUC (normal / katarak) ↓ | E. median abs(d) sumber ↓ |
|---|---|---|---|---|---|---|
| `v2_baseline` | 96.4% | 94.6% | 90.7% | 80.2% / 68.9% | 0.919 / 0.993 | 1.14 / 1.47 |
| `v2_baseline_harmonized` | 97.1% | 97.4% | 96.4% | 97.0% / 95.9% | 0.903 / 0.965 | 0.85 / 0.79 |
| `v2_improved` | 98.6% | 98.2% | 99.1% | 87.1% / 80.6% | 0.937 / 0.999 | 0.82 / 1.07 |
| `v2_harmonized` | 98.6% | 98.0% | 97.9% | 98.5% / 97.4% | 0.854 / 0.928 | 0.81 / 0.55 |
| `v2_harmonized_noblur` | 98.6% | 98.4% | 98.5% | 98.5% / 97.4% | 0.909 / 0.980 | 0.84 / 0.40 |

C/D dihitung pada sumber yang memiliki kedua kelas (ODIR). E: makin rendah makin baik (fitur makin sedikit menyimpan sidik jari sumber); abs(d) = median effect size pergeseran fitur antar sumber di dalam kelas yang sama.

## Eksperimen `v2_baseline`

- Duplikat dibuang: **0**
- Pasien yang matanya ada di train **dan** valid: **0**

| Protokol | n | Akurasi | Sensitivity | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| A. train → valid (split dari config) | 140 | 96.4% | 97.1% | 95.8% | 96.4% | 0.990 |
| B. Bersih: dedup + CV per pasien | 838 | 94.6% | 93.4% | 95.8% | 94.4% | 0.985 |
| C. Satu sumber saja (odir), CV per pasien | 334 | 90.7% | 91.3% | 89.9% | 92.0% | 0.970 |
| D. Latih sumber lain → uji odir | 334 | 80.2% | 68.9% | 96.4% | 80.4% | 0.913 |

**E. Probe sumber** (menebak sumber gambar di dalam kelas yang sama):

- normal: `eyepacs` vs `odir` (n=427) → akurasi 85.2%, AUC 0.919, median abs(d) 1.14
- cataract: `odir` vs `lowres_cataract` (n=341) → akurasi 96.5%, AUC 0.993, median abs(d) 1.47

Akurasi per sumber pada valid (protokol A):

| Sumber | Kelas | n | Akurasi |
|---|---|---|---|
| cataract_series | cataract | 5 | 100.0% |
| eyepacs | normal | 48 | 100.0% |
| img_series | cataract | 6 | 100.0% |
| lowres_cataract | cataract | 24 | 100.0% |
| odir | cataract | 33 | 93.9% |
| odir | normal | 23 | 91.3% |
| other | normal | 1 | 0.0% |

## Eksperimen `v2_baseline_harmonized`

- Duplikat dibuang: **0**
- Pasien yang matanya ada di train **dan** valid: **0**

| Protokol | n | Akurasi | Sensitivity | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| A. train → valid (split dari config) | 140 | 97.1% | 95.6% | 98.6% | 97.0% | 0.994 |
| B. Bersih: dedup + CV per pasien | 838 | 97.4% | 96.6% | 98.1% | 97.3% | 0.991 |
| C. Satu sumber saja (odir), CV per pasien | 334 | 96.4% | 95.9% | 97.1% | 96.9% | 0.987 |
| D. Latih sumber lain → uji odir | 334 | 97.0% | 95.9% | 98.6% | 97.4% | 0.994 |

**E. Probe sumber** (menebak sumber gambar di dalam kelas yang sama):

- normal: `eyepacs` vs `odir` (n=427) → akurasi 86.7%, AUC 0.903, median abs(d) 0.85
- cataract: `odir` vs `lowres_cataract` (n=341) → akurasi 90.0%, AUC 0.965, median abs(d) 0.79

Akurasi per sumber pada valid (protokol A):

| Sumber | Kelas | n | Akurasi |
|---|---|---|---|
| cataract_series | cataract | 5 | 100.0% |
| eyepacs | normal | 48 | 100.0% |
| img_series | cataract | 6 | 83.3% |
| lowres_cataract | cataract | 24 | 100.0% |
| odir | cataract | 33 | 93.9% |
| odir | normal | 23 | 100.0% |
| other | normal | 1 | 0.0% |

## Eksperimen `v2_improved`

- Duplikat dibuang: **0**
- Pasien yang matanya ada di train **dan** valid: **0**

| Protokol | n | Akurasi | Sensitivity | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| A. train → valid (split dari config) | 140 | 98.6% | 100.0% | 97.2% | 98.6% | 0.995 |
| B. Bersih: dedup + CV per pasien | 838 | 98.2% | 97.8% | 98.6% | 98.2% | 0.998 |
| C. Satu sumber saja (odir), CV per pasien | 334 | 99.1% | 99.0% | 99.3% | 99.2% | 0.999 |
| D. Latih sumber lain → uji odir | 334 | 87.1% | 80.6% | 96.4% | 88.0% | 0.974 |

**E. Probe sumber** (menebak sumber gambar di dalam kelas yang sama):

- normal: `eyepacs` vs `odir` (n=427) → akurasi 87.8%, AUC 0.937, median abs(d) 0.82
- cataract: `odir` vs `lowres_cataract` (n=341) → akurasi 98.2%, AUC 0.999, median abs(d) 1.07

Akurasi per sumber pada valid (protokol A):

| Sumber | Kelas | n | Akurasi |
|---|---|---|---|
| cataract_series | cataract | 5 | 100.0% |
| eyepacs | normal | 48 | 100.0% |
| img_series | cataract | 6 | 100.0% |
| lowres_cataract | cataract | 24 | 100.0% |
| odir | cataract | 33 | 100.0% |
| odir | normal | 23 | 95.7% |
| other | normal | 1 | 0.0% |

## Eksperimen `v2_harmonized`

- Duplikat dibuang: **0**
- Pasien yang matanya ada di train **dan** valid: **0**

| Protokol | n | Akurasi | Sensitivity | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| A. train → valid (split dari config) | 140 | 98.6% | 98.5% | 98.6% | 98.5% | 0.998 |
| B. Bersih: dedup + CV per pasien | 838 | 98.0% | 97.8% | 98.1% | 97.9% | 0.997 |
| C. Satu sumber saja (odir), CV per pasien | 334 | 97.9% | 98.0% | 97.8% | 98.2% | 0.995 |
| D. Latih sumber lain → uji odir | 334 | 98.5% | 97.4% | 100.0% | 98.7% | 0.997 |

**E. Probe sumber** (menebak sumber gambar di dalam kelas yang sama):

- normal: `eyepacs` vs `odir` (n=427) → akurasi 77.0%, AUC 0.854, median abs(d) 0.81
- cataract: `odir` vs `lowres_cataract` (n=341) → akurasi 86.8%, AUC 0.928, median abs(d) 0.55

Akurasi per sumber pada valid (protokol A):

| Sumber | Kelas | n | Akurasi |
|---|---|---|---|
| cataract_series | cataract | 5 | 100.0% |
| eyepacs | normal | 48 | 100.0% |
| img_series | cataract | 6 | 100.0% |
| lowres_cataract | cataract | 24 | 100.0% |
| odir | cataract | 33 | 97.0% |
| odir | normal | 23 | 100.0% |
| other | normal | 1 | 0.0% |

## Eksperimen `v2_harmonized_noblur`

- Duplikat dibuang: **0**
- Pasien yang matanya ada di train **dan** valid: **0**

| Protokol | n | Akurasi | Sensitivity | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| A. train → valid (split dari config) | 140 | 98.6% | 98.5% | 98.6% | 98.5% | 0.990 |
| B. Bersih: dedup + CV per pasien | 838 | 98.4% | 98.0% | 98.8% | 98.4% | 0.997 |
| C. Satu sumber saja (odir), CV per pasien | 334 | 98.5% | 98.0% | 99.3% | 98.7% | 0.999 |
| D. Latih sumber lain → uji odir | 334 | 98.5% | 97.4% | 100.0% | 98.7% | 0.999 |

**E. Probe sumber** (menebak sumber gambar di dalam kelas yang sama):

- normal: `eyepacs` vs `odir` (n=427) → akurasi 83.4%, AUC 0.909, median abs(d) 0.84
- cataract: `odir` vs `lowres_cataract` (n=341) → akurasi 92.4%, AUC 0.980, median abs(d) 0.40

Akurasi per sumber pada valid (protokol A):

| Sumber | Kelas | n | Akurasi |
|---|---|---|---|
| cataract_series | cataract | 5 | 100.0% |
| eyepacs | normal | 48 | 100.0% |
| img_series | cataract | 6 | 100.0% |
| lowres_cataract | cataract | 24 | 100.0% |
| odir | cataract | 33 | 97.0% |
| odir | normal | 23 | 100.0% |
| other | normal | 1 | 0.0% |

## Komposisi sumber (setelah dedup)

| Sumber | cataract | normal |
|---|---|---|
| cataract_series | 30 | 0 |
| eyepacs | 0 | 289 |
| img_series | 38 | 0 |
| lowres_cataract | 145 | 0 |
| odir | 196 | 138 |
| other | 0 | 2 |
