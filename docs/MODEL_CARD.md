# Model Card — Deteksi Katarak dari Citra Fundus (GLCM + Random Forest, v2)

> ⚠️ **Bukan alat diagnosis medis.** Proyek riset/edukasi (portofolio), tidak divalidasi secara
> klinis, dan tidak boleh dipakai untuk keputusan perawatan pasien.

> Model CNN (Fase 3, test 140/140) punya kartu sendiri: [MODEL_CARD_CNN.md](MODEL_CARD_CNN.md).
> Model GLCM + RF ini tetap dipertahankan sebagai baseline yang dapat diinterpretasi.

## Ringkasan

| | |
|---|---|
| Tugas | Klasifikasi biner citra fundus retina: **normal (0)** vs **katarak (1)** |
| Versi | `v2_final`, config [`configs/v2_final.yaml`](../configs/v2_final.yaml) |
| Arsitektur | 42 fitur tekstur GLCM → Random Forest (300 pohon, `max_features=0.5`, `min_samples_leaf=5`) |
| Asal | Skripsi (GLCM 4 fitur + RF, 94,5% pada split yang bocor), dikembangkan ulang secara ketat |
| Pemilik | HioSlebeww · lisensi kode MIT |

## Pipeline

1. **Crop ROI** fundus (buang latar hitam)
2. **Harmonisasi lintas sumber**: resize ke 224 px (INTER_AREA) → re-encode JPEG kualitas 75.
   Tujuannya agar resolusi/kompresi kamera asal tidak menjadi jalan pintas.
3. Grayscale → **CLAHE**
4. GLCM 64 level, jarak 1/2/3, sudut 0/45/90/135° → 7 properti × 3 jarak × (mean, range) = 42 fitur
5. Random Forest → probabilitas katarak; threshold 0,5

## Data

- **AMDNet23** (Mendeley Data, doi:10.17632/yj35kjgrv3.1), kelas Normal & Cataract. AMDNet23 adalah
  kompilasi dari beberapa dataset publik: ODIR, DR-200/EyePACS, Eye_Diseases_Classification,
  dan Fundus Dataset.
- Setelah dedup MD5: **978 gambar** (478 katarak / 500 normal). Split **per pasien**
  (mata kiri & kanan selalu di split yang sama), distratifikasi kelas × sumber:
  train 698 / valid 140 / **test 140**. Manifest: [`data/splits/v2.csv`](../data/splits/v2.csv).
- Lisensi dataset belum terverifikasi, sehingga gambar tidak didistribusikan.

## Performa

**Test set terkunci**: dibuka satu kali setelah semua keputusan model diambil. 140 gambar dari
pasien yang tidak pernah dilihat. CI 95% = bootstrap per pasien.

| Metrik | Nilai | CI 95% |
|---|---|---|
| Akurasi | 95,7% | 92,4–98,6 |
| Sensitivity | 97,1% (67/69) | 92,1–100 |
| Specificity | 94,4% (67/71) | 88,6–98,7 |
| ROC-AUC | 0,998 | 0,994–1,000 |

**Generalisasi ke sumber baru** (dev, latih tanpa ODIR → uji ODIR, n = 334): balanced accuracy
99,0% [97,6–100], sensitivity 98,0%. Sebelum harmonisasi, sensitivity-nya hanya 69–81%.

**Per sumber (test):** ODIR 100% katarak / 95,7% normal · EyePACS normal 93,8% ·
katarak resolusi rendah 91,7% · Fundus Dataset 100%.

Estimasi dev (nested CV per pasien) 98,4–98,6% lebih tinggi ±3 poin dari test. Ini wajar karena
data dev dipakai untuk memilih model, dan karena itu yang dilaporkan adalah angka test.

## Penggunaan yang dimaksud

- ✅ Demonstrasi metodologi ML: audit dataset, deteksi shortcut, evaluasi lintas sumber, dan
  pemilihan model yang jujur.
- ✅ Baseline yang dapat diinterpretasi untuk dibandingkan dengan model deep learning.
- ❌ Skrining/diagnosis pasien nyata, atau perangkat medis dalam bentuk apa pun.

## Keterbatasan & risiko

- **Satu dataset kompilasi, tanpa validasi eksternal.** Semua sumber berasal dari AMDNet23.
  Performa pada kamera, populasi, atau rumah sakit lain belum diketahui.
- **Uji lintas sumber terbatas.** Hanya ODIR yang memiliki kedua kelas. Sumber lain hanya
  menyumbang satu kelas, sehingga konfundasi sumber–kelas tidak bisa dihilangkan sepenuhnya
  dengan desain data ini.
- **Sumber masih dapat dideteksi dari fitur** (probe AUC 0,85–0,98). Klasifikasinya terbukti tahan
  lintas sumber pada ODIR, tetapi risiko shortcut pada sumber yang benar-benar baru tetap ada.
- **Test kecil** (n = 140): CI specificity cukup lebar (88,6–98,7%).
- **Threshold 0,5 belum dioptimalkan/dikalibrasi.** AUC 0,998 menunjukkan ranking hampir sempurna,
  jadi sebagian besar kesalahan berasal dari threshold. Threshold baru harus dipilih dari CV dan
  divalidasi di data baru, bukan di test ini.
- **Biner saja.** Kelainan lain (retinopati diabetik, AMD, glaukoma) di luar cakupan dan bisa
  diklasifikasikan keliru. Tidak ada grading keparahan katarak.
- **Kualitas gambar.** AMDNet23 menyaring gambar berkualitas rendah. Foto buram karena
  fokus/gerakan bisa terlihat mirip katarak (fitur terpenting adalah ukuran keburaman/dissimilarity).

## Reproduksi

```bash
katarak make-splits -c configs/baseline_glcm_rf.yaml -o data/splits/v2.csv   # sudah di repo
katarak compare artifacts/v2_harmonized_noblur        # pemilihan model (nested CV)
katarak train -c configs/v2_final.yaml --eval-test    # evaluasi akhir
```

Laporan lengkap: [docs/FINDINGS.md](FINDINGS.md) · artefak: [`reports/2026-11-28/`](../reports/2026-11-28/).
