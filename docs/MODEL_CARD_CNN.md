# Model Card — Deteksi Katarak dari Citra Fundus (CNN EfficientNet-B0, v3)

> ⚠️ **Bukan alat diagnosis medis.** Proyek riset/edukasi (portofolio), tidak divalidasi secara
> klinis, dan tidak boleh dipakai untuk keputusan perawatan pasien.

## Ringkasan

| | |
|---|---|
| Tugas | Klasifikasi biner citra fundus retina: **normal (0)** vs **katarak (1)** |
| Versi | `v3_cnn_masked`, config [`configs/v3_cnn_masked.yaml`](../configs/v3_cnn_masked.yaml) |
| Arsitektur | EfficientNet-B0 (torchvision, bobot ImageNet) → dropout 0,2 → linear 1 logit; ±4 juta parameter, `model.pt` 16 MB |
| Training | AdamW (lr 3e-4, wd 1e-4), warmup + cosine, AMP; backbone dibekukan 1 epoch; augmentasi (random resized crop 0,8–1, flip horizontal, rotasi ±15°, color jitter); early stopping pada potongan **train** per pasien (15%); best epoch 9/15 |
| Pembanding | GLCM + RF ([Model Card v2](MODEL_CARD.md)) pada test set yang sama |
| Pemilik | HioSlebeww · lisensi kode MIT |

## Pipeline

1. **Crop ROI** fundus (buang latar hitam).
2. **Masker lingkaran** (radius 0,95 × setengah sisi terpanjang): membuang tepi masker kamera,
   yang terbukti membawa identitas sumber ([FINDINGS §6.4](FINDINGS.md)).
3. **Harmonisasi lintas sumber**: 224 px → JPEG q75 (sama seperti model GLCM).
4. Normalisasi ImageNet → EfficientNet-B0 → sigmoid → **threshold 0,5** (tidak di-tuning).

## Data

Sama dengan model GLCM: AMDNet23 (kelas Normal & Cataract), 978 gambar setelah dedup, split per
pasien train 698 / valid 140 / **test 140** ([`data/splits/v2.csv`](../data/splits/v2.csv)).
Lisensi dataset belum terverifikasi, sehingga gambar dan galeri Grad-CAM tidak didistribusikan.

## Pemilihan model (data dev saja)

`v3_cnn_raw` vs `v3_cnn_harmonized` seri di data dev, sehingga harmonized dipakai sebagai
incumbent. `v3_cnn_masked` dipilih dengan **aturan yang ditulis sebelum hasilnya ada**: performa
tidak turun > 1 poin **dan** sinyal shortcut turun (probe AUC sumber normal 0,956 → 0,920).

## Performa

**Test set terkunci** (n = 140, pasien yang tidak pernah dilihat), dievaluasi sekali dengan
`katarak cnn-evaluate`, memuat model yang sama persis dengan yang dipilih (tanpa latih ulang).

| Metrik | CNN | CI 95% (exact) | GLCM + RF (pembanding) |
|---|---|---|---|
| Akurasi | **100%** (140/140) | ≥ 97,4% | 95,7% |
| Sensitivity | **100%** (69/69) | ≥ 94,8% | 97,1% |
| Specificity | **100%** (71/71) | ≥ 94,9% | 94,4% |
| ROC-AUC | 1,000 | – | 0,998 |

- Benar di setiap sumber. Keenam kesalahan GLCM diprediksi benar (McNemar exact p = 0,031,
  deskriptif; lihat catatan test di bawah).
- Margin keputusan: normal maks p = 0,07, katarak min p = 0,61 (katarak ringan, pembuluh masih terlihat).
- **Dev:** valid 99,3% [97,8–100]; satu sumber (ODIR, CV 5-fold) 100%; **lintas sumber** (latih
  tanpa ODIR → uji ODIR, n = 334) **100%**.

## Explainability

- Grad-CAM (layer konvolusi terakhir) tersedia lewat `katarak gradcam`.
- **Normal:** perhatian terfokus pada diskus optik, makula, dan pembuluh darah.
- **Katarak:** perhatian difus. Bagian yang jatuh di luar retina adalah artefak resolusi Grad-CAM
  (7×7) untuk bukti global, bukan shortcut, karena sudut yang dimasker bernilai nol di semua gambar.
  Jadi Grad-CAM katarak **tidak** menunjukkan "lokasi katarak". Ia hanya menunjukkan bahwa
  keputusan bersifat global (kabut menyeluruh).

## Penggunaan yang dimaksud

- ✅ Demonstrasi transfer learning yang dievaluasi ketat: protokol bias, ablation pra-registrasi,
  dan test terkunci.
- ✅ Model untuk demo (Fase 4) **dengan disclaimer** → [DEPLOY.md](DEPLOY.md).
- ❌ Skrining/diagnosis pasien nyata, atau perangkat medis dalam bentuk apa pun.

## Keterbatasan & risiko

- **100% di test ≠ model sempurna.** Test kecil (batas bawah CI 97,4%) dan berasal dari **sumber
  yang sama** dengan training. Performa pada kamera/rumah sakit lain **belum diketahui**.
- **Identitas sumber tetap ada di embedding** (probe AUC 0,92 normal, 1,00 katarak). Protokol
  lintas sumber menunjukkan classifier tidak memakainya pada ODIR, tetapi hanya ODIR yang punya
  kedua kelas, jadi uji ini terbatas.
- **Data terseleksi kualitas.** AMDNet23 menyaring gambar buruk, dan banyak katarak yang jelas
  terlihat. Katarak ringan, foto buram karena fokus/gerakan, dan media keruh lain kemungkinan lebih
  sulit. Satu gambar valid buram/beresolusi rendah berlabel normal diprediksi katarak dengan p = 0,9996.
- **Test sudah dibuka dua kali** (GLCM lalu CNN). Pemilihan CNN tidak memakai test, tetapi
  perbandingan kedua model di test bersifat deskriptif.
- **Probabilitas belum dikalibrasi.** Output sangat yakin (mayoritas < 0,001 atau > 0,999), dan ini
  tidak boleh dibaca sebagai "kepastian klinis".
- **Biner saja.** Tidak mendeteksi kelainan lain dan tidak memberi grading keparahan.
- **Tidak mengenali input di luar distribusi.** Gambar biru polos diprediksi "katarak" dengan
  p = 0,98. API/demo menjalankan pemeriksaan heuristik (latar hitam, warna, rasio, resolusi) yang
  memberi peringatan `looks_like_fundus=false`. Ini penyaring kasus jelas, bukan detektor OOD.

## Deployment

| | |
|---|---|
| Artefak | `model.pt` 16,3 MB (bobot + config preprocessing), SHA-256 `61f89bf4…a96dbc` |
| Serving | `katarak serve`: FastAPI `/predict`, `/health`, `/model` + demo Gradio, Docker CPU |
| Latency CPU (2 vCPU, 1 thread) | p50 152 ms, p95 189 ms; dengan Grad-CAM 255 ms; load 1,3 s |
| Ambang | 0,5 (tidak di-tuning di test); demo menandai 0,2–0,8 sebagai "tidak yakin" |
| Browser (GitHub Pages) | ONNX 16,6 MB (prob + Grad-CAM dalam graph), ONNX Runtime Web WASM ±90–150 ms |

## Reproduksi

```bash
pip install -e ".[deep]"   # GPU disarankan → notebooks/colab_v3_final.ipynb
katarak cnn-train -c configs/v3_cnn_masked.yaml
katarak cnn-protocols -c configs/v3_cnn_masked.yaml
katarak gradcam -m artifacts/v3_cnn_masked/model.pt
katarak cnn-evaluate -m artifacts/v3_cnn_masked/model.pt --split test --eval-test   # SATU KALI
```

Laporan lengkap: [docs/FINDINGS.md §6](FINDINGS.md) · artefak:
[`reports/2026-11-28/v3_final/`](../reports/2026-11-28/v3_final/).
