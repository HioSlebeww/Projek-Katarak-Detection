# Perbandingan Model — `v2_harmonized`

n = 838 gambar (train+valid, dedup; test set **tidak** dipakai). Semua angka = prediksi out-of-fold dari **nested CV per pasien** (hyperparameter dipilih di inner CV). Kurung = CI 95% bootstrap per pasien.

| Model | B. bal. acc | B. sensitivity | B. ROC-AUC (fold ± sd) | D. → odir: bal. acc | D. sensitivity | Skor pilih ↑ |
|---|---|---|---|---|---|---|
| `extra_trees` | 98.4% [97.6%–99.3%] | 97.6% [96.0%–99.0%] | 0.996 (0.996 ± 0.007) | 98.4% [97.0%–99.5%] | 97.4% [95.2%–99.5%] | 0.984 |
| `knn` | 97.9% [97.0%–98.9%] | 96.6% [94.9%–98.3%] | 0.995 (0.995 ± 0.008) | 97.9% [96.4%–99.2%] | 96.4% [93.7%–98.9%] | 0.979 |
| `random_forest` ⭐ (skripsi) | 97.7% [96.6%–98.7%] | 97.1% [95.4%–98.5%] | 0.995 (0.996 ± 0.006) | 98.7% [97.6%–99.7%] | 97.4% [95.2%–99.5%] | 0.977 |
| `hist_gradient_boosting` | 97.8% [96.7%–98.7%] | 97.1% [95.3%–98.6%] | 0.995 (0.997 ± 0.004) | 97.2% [95.5%–98.8%] | 95.9% [92.9%–98.4%] | 0.972 |
| `svm` | 98.3% [97.3%–99.1%] | 97.8% [96.3%–99.0%] | 0.997 (0.998 ± 0.003) | 97.1% [95.3%–98.7%] | 94.9% [91.8%–97.9%] | 0.971 |
| `logistic_regression` | 98.7% [97.7%–99.4%] | 98.3% [96.9%–99.5%] | 0.997 (0.998 ± 0.004) | 97.0% [95.1%–98.6%] | 95.4% [92.1%–98.1%] | 0.970 |

Skor pilih = min(bal. acc B, bal. acc D): model harus bagus di data campuran **dan** saat bertemu sumber baru. Model skripsi (`random_forest`) dipertahankan kecuali ada penantang yang unggul > 1% poin (selisih lebih kecil berada di bawah resolusi CI).

**Model terpilih: `random_forest`** dengan hyperparameter `{'max_features': 'sqrt', 'min_samples_leaf': 1}` (inner CV AUC 0.996).

> Catatan: D ikut dipakai untuk memilih, jadi angka D model terpilih sedikit optimistis. Estimasi akhir yang jujur = evaluasi **satu kali** di test set terkunci.
