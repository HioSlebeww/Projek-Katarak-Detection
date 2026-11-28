# Temuan: Apakah Model Benar-Benar Melihat Katarak?

*Analisis 28 Nov 2026 · data: dataset skripsi (1.001 citra fundus) · laporan mentah: [`reports/2026-11-28/`](../reports/2026-11-28/)*

## TL;DR

- ✅ **Refactor tervalidasi.** Pipeline baru menghasilkan angka **identik** dengan skripsi
  (akurasi 94,53%, confusion matrix 96/5/6/94).
- ⚠️ **Dataset terkonfundasi sumber.** Sekitar 60% gambar berasal dari sumber yang **hanya punya satu kelas**.
  Kelas bisa ditebak **93,7%** hanya dari metadata file (resolusi, ukuran file), tanpa melihat isi gambar.
- ⚠️ **Ada kebocoran data.** Ada 23 file salinan manual (`Copy of …`, `… (1)`) dan **37 pasien** yang mata kiri/kanannya terpisah di train dan valid.
- 📉 **Generalisasi ke sumber baru lebih rendah.** Saat diuji pada sumber yang tidak dilihat saat training,
  akurasi turun ke **83–84%** dan **sensitivity ke 74–76%**: sekitar 1 dari 4 katarak terlewat.
- 💡 **Tetap ada sinyal katarak yang nyata.** Dalam satu sumber saja (ODIR, kedua kelas tersedia), fitur GLCM yang
  diperkaya mencapai akurasi **99,0%**, karena katarak membuat foto fundus buram/berkabut, dan itu memang terukur oleh fitur tekstur.

## 1. Komposisi dataset

Sumber diduga dari pola nama file (`src/katarak/sources.py`), setelah duplikat dibuang:

| Dugaan sumber | Contoh nama file | Normal | Katarak | Resolusi median | Ukuran file median |
|---|---|---|---|---|---|
| EyePACS (Kaggle DR) | `10007_left.jpeg` | 337 | 0 | 2672×2333 | 627 KB |
| ODIR-5K | `2203_right.jpg` | 161 | 229 | ~1400×1400 | 160–200 KB |
| katarak resolusi rendah | `_90_4479779.jpg` | 0 | 169 | **228×228** | **6 KB** |
| seri `img_` | `img_0501.jpg` | 0 | 44 | 1486×1485 | 114 KB |
| seri `cataract_` | `cataract_083.jpg` | 0 | 36 | 1486×1485 | 142 KB |
| lain-lain | | 2 | 0 | | |

Artinya:
- **67%** gambar normal berasal dari EyePACS, yang tidak punya satu pun gambar katarak.
- **52%** gambar katarak berasal dari sumber yang tidak punya gambar normal. 169 di antaranya adalah gambar kecil 228 px yang menjadi "buram" saat diperbesar.
- Model bisa mendapat skor tinggi hanya dengan mengenali **kamera/sumber gambar**.

## 2. Hasil audit (`katarak audit`)

| Pemeriksaan | Hasil |
|---|---|
| Uji shortcut: tebak kelas hanya dari metadata file | **93,7% ± 1,3%** (fitur terpenting: ukuran file, tinggi, lebar) |
| Grup duplikat persis (MD5) | 23 (17 di train/katarak, 5 di valid/katarak, 1 di valid/normal) |
| Pasien di train **dan** valid | 37 (18 EyePACS, 19 ODIR) |
| Near-duplicate lintas split (dHash ≤ 4) | 2.046 pasang, tetapi 386 pasang beda kelas → kebanyakan false positive; dHash 64-bit kurang cocok untuk fundus |

## 3. Evaluasi terkontrol bias (`katarak bias-report`)

| Protokol | Baseline (4 fitur) | | | Improved (42 fitur) | | |
|---|---|---|---|---|---|---|
| | **Akurasi** | **Sens.** | **AUC** | **Akurasi** | **Sens.** | **AUC** |
| A. Split asli train → valid *(angka skripsi)* | 94,5% | 94,0% | 0,978 | 98,0% | 100% | 0,987 |
| B. Semua data, dedup, CV per pasien | 95,3% | 95,0% | 0,988 | 98,6% | 98,7% | 0,997 |
| C. **Satu sumber saja (ODIR)**, CV per pasien | **90,3%** | 90,8% | 0,978 | **99,0%** | 99,1% | 1,000 |
| D. **Latih sumber lain → uji ODIR** | **83,3%** | **73,8%** | 0,922 | **84,4%** | **76,0%** | 0,975 |

**E. Probe sumber**, yaitu menebak *sumber* gambar dari fitur GLCM di dalam kelas yang sama:

| Kelas | Sumber yang dibandingkan | Baseline AUC | Improved AUC |
|---|---|---|---|
| Normal | EyePACS vs ODIR | 0,933 | 0,943 |
| Katarak | resolusi rendah vs ODIR | 0,997 | 0,999 |

### Interpretasi

1. **Fitur GLCM menyimpan "sidik jari" sumber** (probe AUC 0,93–0,999). Model punya jalan pintas
   yang bisa dipakai, dan protokol A/B tidak bisa membedakan "melihat katarak" dari "mengenali kamera".
2. **Protokol C** (satu sumber, dua kelas) adalah estimasi sinyal katarak yang paling jujur yang
   tersedia. Untuk baseline, angkanya turun dari 94,5% ke 90,3%. Fitur yang diperkaya justru bertahan di 99%:
   GLCM multi-jarak menangkap tingkat keburaman/kabut, yang memang merupakan efek fisik katarak
   (lensa keruh menghamburkan cahaya). Fitur terpenting: `dissimilarity_d3_mean`, `contrast_d3_mean`, `contrast_d1_range`.
   *Catatan:* di dalam ODIR pun resolusi saja masih bisa menebak kelas ~70% (AUC 0,73), karena
   campuran kamera antar kelas tidak sepenuhnya sama. Jadi angka C masih sedikit optimis.
3. **Protokol D** paling mendekati penggunaan nyata (gambar dari klinik/kamera baru).
   Specificity tetap tinggi (96–97%) tetapi sensitivity anjlok ke 74–76%: model cenderung menyebut
   foto ODIR resolusi tinggi sebagai "normal" karena mirip foto normal EyePACS saat training.
   Ini pola khas *shortcut learning*. Untuk skrining, katarak yang terlewat (false negative) adalah kesalahan yang paling mahal.

## 4. Konsekuensi & langkah berikutnya

| # | Aksi | Tujuan |
|---|---|---|
| 1 | Jadikan **protokol C dan D** sebagai metrik resmi, di samping A | Klaim performa yang bisa dipertanggungjawabkan |
| 2 | Split ulang: buang salinan, **split per pasien**, test set terkunci | Hilangkan kebocoran |
| 3 | **Harmonisasi**: crop ROI, resize ke resolusi bersama, re-encode JPEG kualitas sama | Hapus sidik jari sumber; targetkan **probe AUC turun** sambil C tetap tinggi |
| 4 | Tambah data **ODIR-5K penuh** (kedua kelas, satu sumber) sebagai data utama; sumber lain jadi test eksternal | Dataset yang tidak terkonfundasi |
| 5 | Fase 3 (CNN): evaluasi dengan protokol yang sama + **Grad-CAM** | Bukti visual model melihat lensa/kekeruhan, bukan tepi/latar |

## Cara mereproduksi

```bash
katarak audit -c configs/baseline_glcm_rf.yaml
katarak train -c configs/baseline_glcm_rf.yaml
katarak train -c configs/glcm_rf_improved.yaml
katarak bias-report artifacts/baseline_glcm_rf artifacts/glcm_rf_improved \
    --metadata artifacts/audit/image_metadata.csv
```
