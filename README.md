# Deteksi Katarak — GLCM + Random Forest

**Dari notebook eksperimen ke pipeline ML yang dapat direproduksi.**
Portofolio untuk **ML Engineer / Data Scientist**: pengolahan citra, eksperimen
terkontrol, evaluasi, dan software engineering dalam satu proyek.

> **Research/portfolio only.** Bukan alat diagnosis, bukan alat skrining tervalidasi,
> dan bukan pengganti pemeriksaan dokter mata. Model dua kelas akan tetap memberi
> prediksi untuk gambar di luar domain; belum ada deteksi out-of-distribution.

## Status saat ini

| Bagian | Status |
|---|---|
| Review notebook asli (26 cell) | Selesai; [catatan audit](docs/NOTEBOOK_REVIEW.md) |
| Package Python, konfigurasi, CLI train/evaluate/predict | Tersedia |
| Unit/integration test dengan gambar sintetis | Tersedia; bukan validasi medis |
| Workflow GitHub Actions (lint + format + test) | Disiapkan; status remote belum diverifikasi |
| Dataset beserta sumber/lisensi dan patient-level split | Belum tersedia/terverifikasi |
| Training ulang dan metrik pada data nyata | Belum dilakukan |
| Tuning, CNN pembanding, web demo, Docker, deploy | Roadmap |

### Hasil historis, bukan hasil reproduksi

Output tersimpan di notebook sumber mencatat **800 train** (400/kelas) dan
**201 validasi** (101 normal, 100 cataract): accuracy **94,53%**, precision
**94,95%**, recall **94,00%**, F1 **94,47%**, confusion matrix `[[96, 5], [6, 94]]`.
Angka ini **belum direproduksi** oleh package ini, belum diaudit split/duplikasinya,
dan bukan bukti performa klinis. Tidak ada metrik model baru yang diklaim.

## Quick start

Python **3.10–3.12** menjadi target CI; pengujian lokal awal menggunakan 3.11.
Jalankan dari root repository:

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e '.[dev]'
# Alternatif runtime saja: python -m pip install -r requirements.txt
```

Rentang dependensi ada di `pyproject.toml`; `requirements.txt` memasang package
lokal, **bukan lockfile**. Snapshot versi yang diuji pada Linux/Python 3.11 ada di
`requirements-lock-py311.txt`. Untuk lingkungan sejenis:

```bash
python -m pip install -r requirements-lock-py311.txt
python -m pip install -e . --no-deps
```

### 1. Siapkan dataset berizin

Baca [kontrak dataset dan aturan split](data/README.md). Dataset tidak diunduh
otomatis karena sumber/lisensi belum disepakati. Kedua kelas harus terisi:

```text
data/train/normal/      data/train/cataract/
data/valid/normal/      data/valid/cataract/
```

Edit `config.yaml` bila lokasi berbeda. Path relatif di config dihitung terhadap
lokasi **file config**; argumen path CLI dihitung terhadap working directory.

### 2. Train → evaluate → predict

```bash
python -m cataract_detection train --config config.yaml

python -m cataract_detection evaluate \
  --model artifacts/baseline/model.joblib \
  --data-dir data/valid \
  --output reports/baseline-validation.json

python -m cataract_detection predict path/to/image.jpg \
  --model artifacts/baseline/model.joblib
```

Perintah pendek `cataract` juga tersedia setelah instalasi. `train` hanya membaca
train, **tidak menggunakan valid untuk fit**. Model menyimpan konfigurasi fitur,
sehingga evaluate/predict menggunakan preprocessing yang sama tanpa config baru.
Label `normal=0`, `cataract=1`; prediksi cataract bila `P(cataract) > 0.5`, dan
probabilitas sama besar memilih normal (sesuai argmax sklearn). Ini aturan baseline,
**bukan threshold klinis**. Probabilitas Random Forest belum dikalibrasi dan jangan
ditampilkan sebagai "persentase kepastian diagnosis".

Keluaran:
- `artifacts/baseline/model.joblib`: classifier + konfigurasi fitur + metadata.
- `artifacts/baseline/metadata.json`: versi library, seed, jumlah kelas,
  konfigurasi, nama fitur, manifest path relatif dan SHA-256 data train.
- `reports/baseline-validation.json`: accuracy, balanced accuracy, precision,
  sensitivity/recall, specificity, F1, ROC-AUC, classification report, confusion
  matrix (baris aktual, kolom prediksi), manifest evaluasi.

Folder keluaran diabaikan Git. Ganti `output_dir` per eksperimen agar run lama
tidak tertimpa. Untuk test final, gunakan model yang sudah dipilih, arahkan
`--data-dir data/test`, dan jangan tuning berdasarkan hasilnya.

**Keamanan:** joblib/pickle dapat mengeksekusi kode. Hanya muat artifact buatan
sendiri yang dipercaya; tidak ada fitur upload model dari pengguna. Jangan
membagikan manifest/path/gambar medis tanpa memeriksa privasi dan izin.

### 3. Cek kualitas kode

```bash
ruff check .
ruff format --check .
pytest -q
```

Test membuat gambar sintetis di temporary directory: kesetaraan ekstraksi fitur
dengan metode notebook, quantization, validasi config, gambar corrupt, duplicate
check, artifact roundtrip, dan alur CLI. **Lulus test tidak membuktikan akurasi
pada citra medis.** Dataset tidak diperlukan untuk menjalankan test.

## Metode & arsitektur

```mermaid
flowchart LR
    A[Folder citra berlabel] --> B[Resize 128 x 128]
    B --> C[BGR ke grayscale]
    C --> D[GLCM symmetric + normalized]
    D --> E[Contrast / Correlation / Energy / Homogeneity]
    E --> F[Random Forest 100 pohon, seed 42]
    F --> G[Artifact + metadata]
    G --> H[Evaluasi terpisah / Prediksi CLI]
```

Default mempertahankan metode sumber: distance 1, angle 0 radian, 256 levels,
empat fitur berurutan, dan Random Forest `n_estimators=100, random_state=42`.
Config sudah mendukung multi-distance/angle, pengurangan levels, dan properti
GLCM bawaan tambahan (misalnya dissimilarity/ASM); **belum ada eksperimen untuk
membuktikan manfaatnya**. Entropy dan CNN belum diimplementasikan.

```text
src/cataract_detection/
  config.py       # load YAML, validasi, portable paths
  features.py     # preprocessing + GLCM yang dipakai bersama
  data.py         # label mapping, loading deterministik, hash check
  pipeline.py     # train, artifact, evaluate, predict
  cli.py          # entry point JSON + exit code
config.yaml
pyproject.toml / requirements.txt / requirements-lock-py311.txt
tests/            # unit + integration test, data sintetis
.github/workflows/ci.yml
data/README.md    # kontrak data; tidak ada dataset pasien dalam Git
notebooks/        # aturan notebook eksplorasi dan referensi sumber
docs/             # roadmap, audit notebook, model card awal
```

Loader menolak gambar corrupt serta file ber-byte identik di dalam split.
Evaluasi menolak overlap SHA-256 dengan data train. Pemeriksaan ini **tidak
menggantikan patient-level splitting**, audit near-duplicate, atau validasi
lintas sumber/perangkat. Urutan file sekarang deterministik; hasil training bisa
berbeda dari notebook yang memakai `os.listdir` tanpa sorting dan versi library
berbeda, meskipun seed sama.

## Roadmap portofolio

Lihat **[roadmap bertahap 6–8 minggu](docs/ROADMAP.md)** dengan hasil kerja dan
kriteria selesai, serta **[model card awal](docs/MODEL_CARD.md)**.
Prioritas: sumber data legal → audit split → baseline reproducible → perbandingan
model → analisis error → demo → deployment. Tidak perlu buru-buru menambahkan CNN
atau MLOps kompleks sebelum evaluasinya valid.

## Asal proyek & atribusi

Referensi: [notebook Colab](https://colab.research.google.com/drive/1GdyQ8qhnQY46K3ailrv2BPMU4SmWSwwE?usp=sharing),
`Skripsi_Didik_Prihantoro_50422422.ipynb`, author sesuai informasi pemilik:
**4IA12_Didik Prihantoro**. Notebook dibaca melalui Drive pada 28 November 2026;
lihat [audit](docs/NOTEBOOK_REVIEW.md). Notebook mentah berisi output citra dan
path Drive, sehingga tidak dimasukkan Git. Package adalah restrukturisasi metode,
bukan klaim reproduksi hasil atau pengganti pengakuan karya sumber.

Lisensi kode dan dataset perlu dikonfirmasi pemilik sebelum redistribusi;
repository ini belum menetapkan lisensi baru secara sepihak.
