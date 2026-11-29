# Temuan: Apakah Model Benar-Benar Melihat Katarak?

*Analisis 28 Nov 2026 · data: dataset skripsi (1.001 citra fundus, kelas Normal & Cataract dari
[AMDNet23](https://data.mendeley.com/datasets/yj35kjgrv3/1)) · laporan mentah: [`reports/2026-11-28/`](../reports/2026-11-28/)*

## TL;DR

- ✅ **Refactor tervalidasi.** Pipeline baru menghasilkan angka **identik** dengan skripsi
  (akurasi 94,53%, confusion matrix 96/5/6/94).
- ⚠️ **Dataset terkonfundasi sumber, dan akarnya ada di cara AMDNet23 disusun.** AMDNet23 adalah
  kompilasi beberapa dataset publik. Sekitar 60% gambar berasal dari sumber yang **hanya menyumbang satu kelas**.
  Kelas bisa ditebak **93,7%** hanya dari metadata file (resolusi, ukuran file), tanpa melihat isi gambar.
- ⚠️ **Ada kebocoran data.** Ada 23 file salinan manual (`Copy of …`, `… (1)`) dan **37 pasien** yang mata kiri/kanannya terpisah di train dan valid.
- 📉 **Generalisasi ke sumber baru lebih rendah.** Saat diuji pada sumber yang tidak dilihat saat training,
  akurasi turun ke **83–84%** dan **sensitivity ke 74–76%**: sekitar 1 dari 4 katarak terlewat.
- ✅ **Mitigasi berhasil (v2).** Dengan split per pasien dan **harmonisasi lintas sumber**
  (crop → 224 px → JPEG q75), sensitivity lintas sumber naik **69–81% → 97%**. Akurasi lintas
  sumber kini setara akurasi dalam satu sumber. Perbandingan 6 model dengan nested CV menunjukkan
  pilihan model hanya berpengaruh ±1 poin; **preprocessing yang menentukan** (lihat §5).
- 🎯 **Test set terkunci (dibuka satu kali): akurasi 95,7% [92,4–98,6], sensitivity 97,1%,
  ROC-AUC 0,998**, pada pasien yang belum pernah dilihat. Kesalahan tersebar antar sumber (§5.3).
- 💡 **Tetap ada sinyal katarak yang nyata.** Dalam satu sumber saja (ODIR, kedua kelas tersedia), fitur GLCM yang
  diperkaya mencapai akurasi **99,0%**, karena katarak membuat foto fundus buram/berkabut, dan itu memang terukur oleh fitur tekstur.
- 🧠 **CNN EfficientNet-B0 (Fase 3): test terkunci 140/140 benar** (CI 95% exact: akurasi ≥ 97,4%),
  dan keenam kesalahan GLCM ikut terselesaikan. Di data dev, protokol lintas sumber 100%, bahkan
  tanpa harmonisasi. Kecurigaan shortcut dari Grad-CAM ("notch" di tepi masker) diuji dengan audit
  dan ablation pra-registrasi: tepi masker adalah penanda *sumber*, bukan kelas. Masker lingkaran
  menurunkan informasi sumber di embedding tanpa mengorbankan performa. Batasannya: test berasal
  dari sumber yang sama, dan validasi eksternal belum dilakukan (§6.4).

## 1. Komposisi dataset

Data diambil dari **AMDNet23** (Mendeley Data, doi:10.17632/yj35kjgrv3.1). Menurut paper aslinya
([arXiv:2308.15822](https://arxiv.org/abs/2308.15822), Tabel 1), tiap kelas disusun dari
**kombinasi sumber yang berbeda**. Audit nama file & resolusi menemukan kelompok yang jumlahnya
hampir sama dengan tabel tersebut (setelah duplikat dibuang):

| Sumber asli (paper AMDNet23) | Pola nama file | Normal | Katarak | Resolusi median | Ukuran file median |
|---|---|---|---|---|---|
| DR-200 (Kaggle DR 2015 / EyePACS) — paper: 332 normal | `10007_left.jpeg` | 337 | 0 | 2672×2333 | 627 KB |
| ODIR — paper: 168 normal, 256 katarak | `2203_right.jpg` | 161 | 229 | ~1400×1400 | 160–200 KB |
| Eye_Diseases_Classification — paper: 200 katarak | `_90_4479779.jpg` | 0 | 169 | **228×228** | **6 KB** |
| Fundus Dataset — paper: 44 katarak | `img_0501.jpg`, `cataract_083.jpg` | 0 | 80 | 1486×1485 | 114–142 KB |
| lain-lain | | 2 | 0 | | |

*Pemetaan pola nama file → sumber adalah dugaan berdasarkan nama, resolusi, dan jumlah gambar.*

Artinya:
- **67%** gambar normal berasal dari DR-200/EyePACS, yang tidak menyumbang satu pun gambar katarak.
- **52%** gambar katarak berasal dari sumber yang tidak menyumbang gambar normal. 169 di antaranya adalah gambar kecil 228 px yang menjadi "buram" saat diperbesar.
- Model bisa mendapat skor tinggi hanya dengan mengenali **kamera/sumber gambar**.
- Paper AMDNet23 juga menyaring gambar dengan *quality assessment* berbasis ketajaman tepi. Untuk
  kelas katarak, yang fotonya memang buram, penyaringan ini bisa menambah bias seleksi.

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

| Kelas | Sumber yang dibandingkan | Baseline AUC | Improved AUC | Baseline median abs(d) | Improved median abs(d) |
|---|---|---|---|---|---|
| Normal | EyePACS vs ODIR | 0,933 | 0,943 | 1,14 | 0,82 |
| Katarak | resolusi rendah vs ODIR | 0,997 | 0,999 | 1,43 | 1,02 |

*abs(d) = median effect size (Cohen's d) pergeseran fitur akibat sumber. d ≥ 0,8 tergolong "besar".
Metrik ini melengkapi probe AUC yang cepat jenuh mendekati 1.*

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
| 2 | ✅ Split ulang: buang salinan, **split per pasien**, test set terkunci | Hilangkan kebocoran |
| 3 | ✅ **Harmonisasi**: crop ROI, resize ke resolusi bersama, re-encode JPEG kualitas sama | D naik ke 98,5% (§5) |
| 4 | Tambah data **ODIR-5K penuh** (kedua kelas, satu sumber) sebagai data utama; sumber lain jadi test eksternal | Dataset yang tidak terkonfundasi |
| 5 | Terapkan protokol C/D pada **4 kelas AMDNet23** (Normal, Diabetes, AMD, Cataract) | Menguji apakah konfundasi sumber juga memengaruhi kelas lain di dataset publik ini |
| 6 | Fase 3 (CNN): evaluasi dengan protokol yang sama + **Grad-CAM** | Bukti visual model melihat lensa/kekeruhan, bukan tepi/latar |

## 5. Mitigasi: dataset bersih v2 + harmonisasi lintas sumber ✅

*Run Colab 28 Nov 2026 · laporan: [`reports/2026-11-28/v2/`](../reports/2026-11-28/v2/)*

**Dataset v2** (`data/splits/v2.csv`): 978 gambar (23 salinan dibuang), split per pasien
train/valid/test = 698/140/140, stratifikasi kelas × sumber, **0 pasien bocor**, test set dikunci.
Semua angka di bawah memakai train+valid saja (n = 838).

**Harmonisasi**: crop ROI → resize ke 224 px (≈ resolusi sumber terkecil) → (opsional blur σ=1)
→ re-encode JPEG q75. Tujuannya membuat semua sumber "terlihat" sama di level piksel/kompresi.

### 5.1 Ablation harmonisasi (Random Forest)

| Config | Fitur | Harmonisasi | B. bersih | C. ODIR saja | **D. sumber lain → ODIR** (acc / sens) | E. probe AUC (normal / katarak) | E. median abs(d) |
|---|---|---|---|---|---|---|---|
| `v2_baseline` | 4 | – | 94,6% | 90,7% | 80,2% / **68,9%** | 0,919 / 0,993 | 1,14 / 1,47 |
| `v2_baseline_harmonized` | 4 | ✅ + blur | 97,4% | 96,4% | 97,0% / **95,9%** | 0,903 / 0,965 | 0,85 / 0,79 |
| `v2_improved` | 42 | – | 98,2% | 99,1% | 87,1% / **80,6%** | 0,937 / 0,999 | 0,82 / 1,07 |
| `v2_harmonized` | 42 | ✅ + blur | 98,0% | 97,9% | 98,5% / **97,4%** | 0,854 / 0,928 | 0,81 / 0,55 |
| `v2_harmonized_noblur` | 42 | ✅ | 98,4% | 98,5% | 98,5% / **97,4%** | 0,909 / 0,980 | 0,84 / 0,40 |

**Interpretasi**

1. **Harmonisasi menutup celah generalisasi.** Sensitivity lintas sumber naik dari 69% → 96%
   (4 fitur) dan 81% → 97% (42 fitur). Katarak yang terlewat di sumber baru turun dari
   **±1 dari 3** menjadi **±1 dari 40**. Akurasi lintas sumber (D) kini setara dengan akurasi
   dalam satu sumber (C). Itulah tanda model tidak lagi bergantung pada sidik jari sumber.
2. **Harmonisasi juga membantu di dalam satu sumber.** Untuk fitur skripsi, C naik 90,7% → 96,4%.
   Ini konsisten dengan temuan bahwa ODIR sendiri heterogen: resolusi saja memberi AUC 0,73 di
   dalam ODIR.
3. **Sumber masih bisa ditebak (probe AUC 0,85–0,98), tetapi tidak lagi dipakai.** Harmonisasi
   tidak menghapus semua jejak sumber. Namun keputusan kelas tidak lagi bergantung padanya:
   *debiasing* yang berhasil tidak harus membuat sumber tak terdeteksi, yang penting
   **klasifikasinya invarian terhadap sumber** (yang diukur oleh D).
4. **Blur tidak diperlukan pada data asli.** Blur memang menurunkan probe AUC, tetapi tidak
   memperbaiki D dan sedikit menurunkan C (97,9% vs 98,5%). Uji sintetis sebelumnya
   menyarankan blur, sedangkan data asli tidak. **Pelajarannya: uji sintetis berguna untuk
   sanity check, tetapi keputusan diambil dari ablation pada data asli.** Pipeline final memakai
   varian **tanpa blur** (lebih sederhana, setara/lebih baik).

### 5.2 Perbandingan model + tuning (`katarak compare`)

6 model × grid hyperparameter, **nested CV per pasien**: inner CV memilih hyperparameter, outer CV
mengestimasi performa. Uji lintas sumber D di-tuning ulang tanpa ODIR. CI 95% = bootstrap per
pasien. Fitur: `v2_harmonized_noblur`.

| Model | B. bal. acc [CI 95%] | D. → ODIR bal. acc [CI 95%] | D. sensitivity |
|---|---|---|---|
| SVM (RBF) | 99,2% [98,4–99,7] | 98,9% [97,6–99,8] | 98,5% |
| **Random Forest** ⭐ (model skripsi) | 98,6% [97,6–99,3] | 99,0% [97,6–100] | 98,0% |
| HistGradientBoosting | 98,9% [98,0–99,6] | 98,5% [97,3–99,5] | 96,9% |
| Extra Trees | 98,4% [97,5–99,2] | 98,7% [97,3–99,8] | 97,4% |
| kNN | 98,4% [97,4–99,2] | 98,5% [96,8–99,7] | 96,9% |
| Logistic Regression | 98,9% [98,2–99,6] | 97,4% [95,8–99,0] | 94,9% |

**Keputusan:** semua model berada dalam ±1 poin dengan CI yang tumpang-tindih, jadi
**pilihan model jauh kurang penting dibanding preprocessing** (harmonisasi: +17 poin sensitivity D).
Random Forest dipertahankan (aturan: ganti model hanya jika penantang unggul > 1 poin) dengan
hyperparameter hasil tuning `max_features=0.5, min_samples_leaf=5` →
[`configs/v2_final.yaml`](../configs/v2_final.yaml). Evaluasi akhir dilakukan **satu kali** di
test set terkunci: [`notebooks/colab_v2_final_test.ipynb`](../notebooks/colab_v2_final_test.ipynb).

**Keterbatasan:** D hanya mencakup satu sumber campuran (ODIR, n = 334) dan ikut dipakai untuk
memilih preprocessing/model, sehingga sedikit optimistis. Estimasi jujur = test set terkunci;
validasi eksternal (dataset lain) tetap diperlukan.

### 5.3 Evaluasi akhir: test set terkunci (dibuka satu kali) ✅

Model final `configs/v2_final.yaml` dilatih di train (698), lalu diuji **satu kali** di test (140
gambar, pasien yang tidak pernah muncul di train/valid). CI 95% = bootstrap per pasien.
Laporan: [`reports/2026-11-28/v2_final/`](../reports/2026-11-28/v2_final/).

| Metrik | Test | CI 95% |
|---|---|---|
| Akurasi | **95,7%** | 92,4–98,6 |
| Sensitivity (katarak terdeteksi) | **97,1%** (67/69) | 92,1–100 |
| Specificity (normal benar) | **94,4%** (67/71) | 88,6–98,7 |
| ROC-AUC | **0,998** | 0,994–1,000 |
| Precision / F1 | 94,4% / 95,7% | |

| Sumber | Kelas | n | Akurasi |
|---|---|---|---|
| ODIR | katarak / normal | 33 / 23 | 100% / 95,7% |
| EyePACS (DR-200) | normal | 48 | 93,8% |
| Eye_Diseases_Classification (res. rendah) | katarak | 24 | 91,7% |
| Fundus Dataset (2 seri) | katarak | 12 | 100% |

**Interpretasi**

1. **Angka akhir yang jujur: 95,7% akurasi, 97,1% sensitivity.** Angka ini mirip angka skripsi
   (94,5%), tetapi kini diperoleh tanpa salinan, tanpa pasien bocor, dari pasien yang belum pernah
   dilihat, dan dengan model yang terbukti tahan lintas sumber. Sensitivity juga lebih tinggi
   (97,1% vs 94,0%).
2. **Lebih rendah ±3 poin dari estimasi CV (98,4–98,6%), sesuai peringatan sebelumnya.**
   Preprocessing/model dipilih memakai data dev, sehingga estimasi dev sedikit optimistis.
   Selisih ini setara 4 kesalahan tambahan dan masih di dalam CI test. Inilah alasan test set
   dikunci: angka yang dilaporkan adalah angka test, bukan angka CV.
3. **Kesalahan tersebar, tidak terkumpul di satu sumber, dan berpindah tempat.** Sebelum
   harmonisasi, sumber satu-kelas (EyePACS, resolusi rendah) selalu 100% benar karena sumber =
   kelas, dan kesalahan menumpuk di ODIR. Sekarang ODIR hampir sempurna, dan kesalahan muncul di
   sumber satu-kelas (3 FP EyePACS, 2 FN resolusi rendah). Ini konsisten dengan model yang **tidak
   lagi memakai identitas sumber sebagai jalan pintas**.
4. **AUC 0,998 tetapi akurasi 95,7%: masalahnya threshold, bukan ranking.** Hampir semua katarak
   mendapat skor lebih tinggi daripada hampir semua normal, tetapi threshold default 0,5 tidak
   optimal untuk distribusi test. Threshold **tidak** boleh disetel ulang memakai test. Perbaikan
   yang benar adalah memilih threshold dari prediksi out-of-fold CV (mis. target sensitivity ≥ 98%)
   dan memvalidasinya di data eksternal baru.
5. **Fitur terpenting: dissimilarity GLCM** (jarak 1–3 piksel, ±87% importance). Fitur ini mengukur
   perbedaan intensitas antar piksel bertetangga, yang turun saat lensa keruh membuat citra fundus
   buram. Ini masuk akal secara klinis.

**Gambar yang salah prediksi** (untuk ditinjau visual):
`_193_6483689.jpg` & `_182_8895927.jpg` (katarak → normal, p = 0,38 / 0,10);
`10419_left.jpeg`, `1021_right.jpeg`, `2437_left.jpeg` (EyePACS normal → katarak, p = 0,73–0,86);
`478_right.jpg` (ODIR normal → katarak, p = 0,62).

## 6. Fase 3: CNN transfer learning + Grad-CAM ✅

*EfficientNet-B0 (bobot ImageNet), fine-tune di split v2 (train 698), early stopping memakai
potongan train per pasien, T4 GPU. Semua angka di bagian ini dari data dev (train+valid). Test
belum dibuka untuk CNN. Laporan mentah (agregat):
[`reports/2026-11-28/v3/`](../reports/2026-11-28/v3/).*

### 6.1 Hasil data dev: CNN vs GLCM+RF

| Model | Valid acc [CI 95%] | C: satu sumber (ODIR) | D: lintas sumber acc / sens | Probe AUC sumber (normal / katarak) |
|---|---|---|---|---|
| GLCM+RF harmonized (referensi v2) | 98,6% | 98,5% | 98,5% / 97,4% | 0,909 / 0,980 |
| `v3_cnn_raw` | 99,3% [97,8–100] | 100% | 100% / 100% | 0,952 / 1,000 |
| `v3_cnn_harmonized` | 99,3% [97,8–100] | 100% | 99,7% / 99,5% | 0,956 / 1,000 |
| Embedding ImageNet saja (tanpa fine-tune) | – | – | – | 0,998 / 1,000 |

- **Valid:** kedua CNN TN 71, FP 1, FN 0, TP 68 (sensitivity 100%, AUC 0,9998). Satu-satunya
  kesalahan sama di kedua config: `example.jpg` (sumber tak dikenal, normal → katarak, p = 0,95–0,98).
- **Protokol D sempurna/hampir sempurna** (1 kesalahan dari 334 gambar ODIR yang tidak pernah
  dilihat). CNN **tidak bergantung pada shortcut sumber untuk generalisasi**. Bahkan tanpa
  harmonisasi, CNN mencapai 100% di D, padahal GLCM+RF tanpa harmonisasi turun ke 80–87%.
  Fitur CNN jauh lebih tahan terhadap perbedaan format/kompresi dibanding tekstur GLCM.
- **Tapi embedding CNN tetap "tahu" sumbernya.** Probe linear menebak sumber dari embedding dengan
  AUC 0,95 (normal) dan 1,00 (katarak), lebih tinggi daripada GLCM. Embedding ImageNet mentah bahkan
  0,998, artinya identitas kamera/sumber terekam di representasi visual generik apa pun. Probe pada
  1.280 dimensi juga lebih mudah daripada pada 42 fitur GLCM, jadi angka ini tidak bisa dibandingkan
  apple-to-apple. Kesimpulan yang aman: **informasi sumber ada di embedding, tetapi classifier tidak
  membutuhkannya** (bukti: protokol D).
- **Raw vs harmonized seri** di semua metrik (selisih 1 gambar di D, ±0,004 di probe). Training
  konvergen sangat cepat (AUC stop-set 1,0 sejak epoch 2, best epoch 5–6).

### 6.2 Grad-CAM: ke mana CNN melihat?

| Kelas (valid) | Massa CAM di luar retina | Luas area di luar retina | Rasio |
|---|---|---|---|
| Normal | 0,6–0,8% | 15–16% | 0,04–0,06× |
| Katarak | 31–33% | 18–19% | **1,8×** |

- **Normal:** perhatian terfokus pada **diskus optik, makula, dan pembuluh darah** di sekitarnya.
  Ini konsisten dengan logika "retina terlihat tajam → bukan katarak".
- **Katarak:** perhatian **menyebar dan condong ke tepi/sudut**. Kemungkinan penjelasannya:
  bukti katarak bersifat global (seluruh gambar berkabut, tidak ada struktur lokal), sedangkan
  Grad-CAM pada peta 7×7 cenderung "bocor" ke tepi untuk bukti difus. Penjelasan ini masuk akal,
  tetapi tidak bisa dibuktikan dari Grad-CAM saja.
- **Kecurigaan spesifik: "notch".** Beberapa gambar `cataract_series`/`img_series` punya tonjolan
  kecil masker kamera di tepi kanan atas lingkaran fundus, dan Grad-CAM sering panas di titik itu.
  Satu-satunya error valid (`example.jpg`, normal) **juga punya notch** dan Grad-CAM-nya menyorot
  area yang sama. Ini bukti n = 1, jadi diperlakukan sebagai **hipotesis**, bukan temuan.

### 6.3 Uji hipotesis notch (pra-registrasi)

Dua uji, keduanya di data dev ([`notebooks/colab_v3_final.ipynb`](../notebooks/colab_v3_final.ipynb)):

1. **`katarak rim-audit`:** skor tonjolan lokal di tepi masker fundus per gambar (train+valid),
   prevalensi per sumber × kelas, dan AUC skor notch saja untuk menebak label (0,5 = tidak informatif).
2. **Ablation `v3_cnn_masked`** = `v3_cnn_harmonized` + **masker lingkaran** (radius 0,95 × setengah
   sisi terpanjang setelah crop; memakai sisi *terpanjang* agar fundus EyePACS yang terpotong
   atas/bawah tidak kehilangan sisi kiri/kanannya, yang justru akan menciptakan artefak baru).

**Aturan seleksi CNN untuk test, ditetapkan sebelum hasil ablation ada:**

- *Incumbent* = `v3_cnn_harmonized`. Raw dan harmonized seri di data dev. Harmonized dipilih
  karena memakai preprocessing yang sama dengan GLCM final, sehingga perbandingan di test
  apple-to-apple, dan secara desain menghapus isyarat format file.
- `v3_cnn_masked` menggantikan incumbent **hanya jika semua syarat terpenuhi**:
  - (a) akurasi valid ≥ incumbent − 1 poin;
  - (b) akurasi **dan** sensitivity protokol D ≥ incumbent − 1 poin;
  - (c) sinyal shortcut turun, yaitu probe AUC normal turun ≥ 0,02 **atau** massa CAM di luar
    retina pada kelas katarak turun ≥ 0,05 (dari 0,312).
- Model terpilih dievaluasi di test **satu kali** dengan `katarak cnn-evaluate --eval-test`.
  Perintah ini memuat `model.pt` yang sama persis tanpa melatih ulang (training GPU tidak
  deterministik), dengan threshold tetap 0,5.

> ⚠️ Transparansi: test set (n = 140) sudah pernah dibuka sekali untuk GLCM+RF (§5.3). Test
> untuk CNN dibuka sekali juga, tanpa tuning sesudahnya. Karena dua model diuji di test yang sama,
> perbandingan keduanya di test bersifat deskriptif. Klaim utama tetap bertumpu pada protokol dev
> (C/D/E) yang sudah dilaporkan di atas.

### 6.4 Hasil: audit notch, ablation, dan test terkunci ✅

*Run [`notebooks/colab_v3_final.ipynb`](../notebooks/colab_v3_final.ipynb), T4 GPU. Artefak agregat:
[`reports/2026-11-28/v3_final/`](../reports/2026-11-28/v3_final/).*

**(1) Audit notch (`rim-audit`, train + valid, n = 838): notch bukan isyarat kelas.**

| Sumber · kelas | n | Tepi tidak rapi (skor > 0,05) | Median skor |
|---|---|---|---|
| lowres_cataract · katarak | 145 | **95%** | 0,070 |
| EyePACS · normal | 289 | 39% | 0,034 |
| cataract_series / img_series · katarak | 30 / 38 | 33% / 34% | 0,042 |
| ODIR · katarak / normal | 196 / 138 | 1% / 1% | 0,013 / 0,009 |

- Skor tepi saja hampir tidak bisa menebak label: AUC **0,55** (semua) dan 0,62 (dalam ODIR).
  Tepi yang tidak rapi juga sering muncul di EyePACS normal.
- Tepi masker paling khas untuk `lowres_cataract` (AUC 0,79 vs EyePACS). Jadi tepi adalah **penanda
  sumber** sedang, bukan penanda kelas.
- Keterbatasan: detektor ini kasar. Prevalensinya sensitif terhadap threshold (pada 0,08:
  lowres 32%, EyePACS 17%), jadi angkanya dibaca sebagai indikasi, bukan ukuran pasti.

**(2) Ablation masker lingkaran: performa tetap, informasi sumber di embedding berkurang.**

| Dev | `v3_cnn_harmonized` | `v3_cnn_masked` |
|---|---|---|
| Valid acc [CI 95%] | 99,3% [97,8–100] | 99,3% [97,8–100] |
| C / D acc (D sens) | 100% / 99,7% (99,5%) | 100% / **100% (100%)** |
| Probe sumber normal: fine-tuned / ImageNet | 0,956 / 0,998 | **0,920** / **0,964** |
| Probe sumber katarak (fine-tuned) | 1,000 | 1,000 |
| Rasio CAM-luar / luas-luar (katarak) | 1,76× | 1,32× |

- Aturan pra-registrasi terpenuhi lewat syarat (c) **probe AUC normal turun 0,036**:
  (a) ✅, (b) ✅, (c) ✅ → **`v3_cnn_masked` terpilih**. Syarat CAM tidak terpenuhi: massa CAM di luar
  justru naik (0,312 → 0,346), karena masker memperluas area luar dari 18% ke 27%.
- **Membuang tepi saja sudah mengurangi informasi sumber, bahkan di embedding ImageNet yang belum
  di-fine-tune** (0,998 → 0,964). Artinya bentuk/tepi masker kamera memang membawa identitas sumber.
- **`example.jpg` tetap salah** (p = 0,9996) walau notch-nya dihapus. Hipotesis "notch menyebabkan
  error ini" **terbantah**. Gambar ini beresolusi rendah dan tampak buram, sehingga bisa jadi mirip
  kabut katarak, atau labelnya keliru. Asal sumbernya tidak diketahui, jadi tidak bisa dipastikan.
- **Pelajaran metodologis tentang Grad-CAM.** Setelah masker, sudut gambar bernilai nol
  untuk *semua* gambar di kedua kelas, tetapi Grad-CAM katarak tetap "panas" di sudut. Perhatian itu
  tidak mungkin berasal dari piksel di sudut. Itu adalah fitur global (receptive field besar)
  yang diproyeksikan ke grid 7×7. Jadi metrik "CAM di luar retina" **tidak valid sebagai detektor
  shortcut untuk bukti yang difus** seperti katarak. Untuk kelas normal (bukti lokal: diskus,
  pembuluh) metrik ini tetap bermakna (0,01–0,02).

**(3) 🔓 Test terkunci (dibuka sekali, `cnn-evaluate`, model yang sama persis, threshold 0,5).**

| Model (test yang sama, n = 140) | Akurasi | Sensitivity | Specificity | ROC-AUC | TN / FP / FN / TP |
|---|---|---|---|---|---|
| GLCM + RF (`v2_final`, §5.3) | 95,7% [92,4–98,6] | 97,1% | 94,4% | 0,998 | 67 / 4 / 2 / 67 |
| **CNN `v3_cnn_masked`** | **100%** (140/140) | **100%** (69/69) | **100%** (71/71) | **1,000** | 71 / 0 / 0 / 69 |

- **CI 95% exact (Clopper–Pearson):** akurasi ≥ **97,4%**, sensitivity ≥ 94,8%, specificity ≥
  94,9%. Bootstrap per pasien tidak informatif bila tidak ada kesalahan (CI [1, 1]).
- Benar di **setiap sumber**: ODIR (katarak 33, normal 23), EyePACS 48, lowres 24,
  cataract_series 6, img_series 6.
- **Keenam kesalahan GLCM semuanya diprediksi benar oleh CNN** dengan margin besar (p 0,00002–0,07
  untuk normal, ≥ 0,9996 untuk katarak). McNemar exact: 6 vs 0, **p = 0,031**.
- Margin keputusan lebar: normal maks p = 0,071, katarak min p = 0,609. Hanya 1 dari 140 gambar
  yang jatuh di antara 0,1 dan 0,9. Gambar itu katarak `cataract_series` dengan pembuluh darah masih
  terlihat jelas, kemungkinan katarak ringan, dan secara klinis memang kasus tersulit.
- Grad-CAM test konsisten dengan valid: normal fokus diskus/makula (CAM di luar retina 1%).

**Cara membaca 100% dengan jujur:**

1. Ini **bukan** bukti model sempurna. Batas bawah CI 97,4% dari n = 140, dan test berasal dari
   **sumber yang sama** dengan training (pasien baru, tetapi kamera dan dataset sama).
2. AMDNet23 menyaring gambar berkualitas rendah dan banyak berisi katarak yang jelas terlihat.
   Pada data ini, tugas biner ini **hampir jenuh untuk CNN**. Sisa risiko yang sebenarnya adalah
   **validitas eksternal** (kamera lain, katarak ringan, foto buram karena fokus) dan belum teruji.
3. Test ini **dibuka untuk kedua kalinya** (pertama untuk GLCM). Pemilihan CNN dilakukan sepenuhnya
   di data dev dengan aturan yang ditulis sebelumnya, dan tidak ada tuning sesudahnya. Meski begitu,
   perbandingan GLCM vs CNN di test (dan p McNemar) dibaca sebagai **deskriptif**.
4. Kesimpulan yang didukung bukti: CNN mengungguli GLCM secara konsisten di dev (protokol C/D)
   dan di test, dan keunggulannya bukan karena shortcut sumber (protokol D 100% tanpa ODIR saat
   training, error GLCM pada sumber satu-kelas hilang). Namun embedding CNN tetap menyimpan
   identitas sumber (probe 0,92–1,0), sehingga **validasi pada dataset eksternal adalah langkah
   berikutnya yang paling penting**.

## Catatan untuk pengguna AMDNet23 lainnya

Karena konfundasi ini berasal dari cara dataset disusun, model **apa pun** (termasuk CNN) yang
dilatih dan diuji dengan split acak pada AMDNet23 berpotensi mendapat skor yang terlalu optimis.
Evaluasi per sumber (protokol C/D) disarankan sebelum membandingkan angka akurasi antar penelitian.

## Cara mereproduksi

```bash
katarak audit -c configs/baseline_glcm_rf.yaml
katarak train -c configs/baseline_glcm_rf.yaml
katarak train -c configs/glcm_rf_improved.yaml
katarak bias-report artifacts/baseline_glcm_rf artifacts/glcm_rf_improved \
    --metadata artifacts/audit/image_metadata.csv

# v2 (atau jalankan notebooks/colab_v2_experiments.ipynb)
for c in v2_baseline v2_baseline_harmonized v2_improved v2_harmonized v2_harmonized_noblur; do
    katarak train -c configs/$c.yaml
done
katarak bias-report artifacts/v2_* --output-dir artifacts/bias_v2
katarak compare artifacts/v2_harmonized_noblur        # nested CV 6 model, ±5 menit di CPU
katarak train -c configs/v2_final.yaml --eval-test     # evaluasi akhir, SATU KALI

# v3 CNN (GPU; notebooks/colab_v3_cnn.ipynb lalu notebooks/colab_v3_final.ipynb)
for c in v3_cnn_raw v3_cnn_harmonized v3_cnn_masked; do
    katarak cnn-train -c configs/$c.yaml && katarak cnn-protocols -c configs/$c.yaml
    katarak gradcam -m artifacts/$c/model.pt
done
katarak rim-audit --data-root data/raw                  # prevalensi notch (train+valid)
katarak cnn-evaluate -m artifacts/<terpilih>/model.pt --split test --eval-test   # SATU KALI
```
