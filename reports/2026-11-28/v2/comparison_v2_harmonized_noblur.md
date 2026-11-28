# Perbandingan Model — `v2_harmonized_noblur`

n = 838 gambar (train+valid, dedup; test set **tidak** dipakai). Semua angka = prediksi out-of-fold dari **nested CV per pasien** (hyperparameter dipilih di inner CV). Kurung = CI 95% bootstrap per pasien.

| Model | B. bal. acc | B. sensitivity | B. ROC-AUC (fold ± sd) | D. → odir: bal. acc | D. sensitivity | Skor pilih ↑ |
|---|---|---|---|---|---|---|
| `svm` | 99.2% [98.4%–99.7%] | 98.8% [97.6%–99.8%] | 0.995 (0.997 ± 0.005) | 98.9% [97.6%–99.8%] | 98.5% [96.5%–100.0%] | 0.989 |
| `random_forest` ⭐ (skripsi) | 98.6% [97.6%–99.3%] | 97.8% [96.0%–99.0%] | 0.995 (0.996 ± 0.007) | 99.0% [97.6%–100.0%] | 98.0% [95.2%–100.0%] | 0.986 |
| `hist_gradient_boosting` | 98.9% [98.0%–99.6%] | 98.3% [96.7%–99.5%] | 0.993 (0.999 ± 0.002) | 98.5% [97.3%–99.5%] | 96.9% [94.5%–99.0%] | 0.985 |
| `extra_trees` | 98.4% [97.5%–99.2%] | 97.6% [95.7%–99.0%] | 0.996 (0.997 ± 0.006) | 98.7% [97.3%–99.8%] | 97.4% [94.5%–99.5%] | 0.984 |
| `knn` | 98.4% [97.4%–99.2%] | 97.3% [95.5%–98.8%] | 0.992 (0.993 ± 0.009) | 98.5% [96.8%–99.7%] | 96.9% [93.6%–99.5%] | 0.984 |
| `logistic_regression` | 98.9% [98.2%–99.6%] | 98.3% [97.0%–99.5%] | 0.997 (0.999 ± 0.002) | 97.4% [95.8%–99.0%] | 94.9% [91.6%–98.0%] | 0.974 |

Skor pilih = min(bal. acc B, bal. acc D): model harus bagus di data campuran **dan** saat bertemu sumber baru. Model skripsi (`random_forest`) dipertahankan kecuali ada penantang yang unggul > 1% poin (selisih lebih kecil berada di bawah resolusi CI).

**Model terpilih: `random_forest`** dengan hyperparameter `{'max_features': 0.5, 'min_samples_leaf': 5}` (inner CV AUC 0.997).

> Catatan: D ikut dipakai untuk memilih, jadi angka D model terpilih sedikit optimistis. Estimasi akhir yang jujur = evaluasi **satu kali** di test set terkunci.
