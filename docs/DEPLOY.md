# Serving & Deploy (Fase 4)

Dua cara menyajikan model:
- **Demo statis di GitHub Pages** (§4): model + Grad-CAM berjalan *di browser* (ONNX Runtime Web),
  tanpa server.
- **Server Python** (§1–3, §5): satu proses menyajikan **demo web** (Gradio, di `/`) dan
  **REST API** (FastAPI): `GET /health`, `GET /model`, `POST /predict`, Swagger di `/docs`.

Keduanya memakai CNN `v3_cnn_masked` ([Model Card](MODEL_CARD_CNN.md)).

> ⚠️ Bukan alat diagnosis medis. Setiap respons API dan halaman demo menyertakan disclaimer.

## 1. Menjalankan lokal

```bash
pip install -e ".[serve]"                    # torch, fastapi, uvicorn, gradio
katarak serve --model artifacts/v3_cnn_masked/model.pt --preload
# → http://localhost:7860 (demo) · http://localhost:7860/docs (API)
```

Model (16 MB) tidak ada di git. Sumbernya, sesuai urutan prioritas:
1. `--model path`;
2. env `KATARAK_MODEL_PATH`;
3. env `KATARAK_MODEL_URL` + `KATARAK_MODEL_SHA256` (diunduh sekali ke `~/.cache/katarak`,
   SHA-256 diverifikasi);
4. default `artifacts/v3_cnn_masked/model.pt`.

SHA-256 model rilis `v3_cnn_masked`:
`61f89bf41ec9fcf7063629e9698d6f4339394564ef32a38a9f0ce52477a96dbc`

## 2. Memakai API

```bash
curl -F file=@fundus.jpg "http://localhost:7860/predict?gradcam=true"
```

```python
import requests
r = requests.post("http://localhost:7860/predict", files={"file": open("fundus.jpg", "rb")})
print(r.json())
```

Struktur respons (dipotong; nilai ilustratif):

```json
{
  "label": "cataract",
  "prob_cataract": 0.9991,
  "probabilities": {"normal": 0.0009, "cataract": 0.9991},
  "threshold": 0.5,
  "input_check": {"looks_like_fundus": true, "warnings": [], "stats": {"dark_fraction": 0.33}},
  "latency_ms": 152.4,
  "model": "v3_cnn_masked",
  "disclaimer": "Bukan alat diagnosis medis. ..."
}
```

| Kode | Arti |
|---|---|
| 400 | file kosong |
| 413 | file > 10 MB |
| 415 | bukan gambar yang dapat dibaca |
| 422 | field `file` tidak dikirim |
| 503 | model belum tersedia (cek `KATARAK_MODEL_*`) |

Gambar dengan sisi > 4096 px diperkecil dulu.

### Pemeriksaan input (`input_check`)

Model hanya pernah melihat foto fundus. Tanpa pemeriksaan ini, **gambar apa pun tetap mendapat
prediksi yang tampak yakin**. Contohnya, gambar biru polos diprediksi *katarak* dengan p = 0,98.
Heuristik di `katarak/quality.py` memeriksa:
- latar hitam/lingkaran khas fundus;
- rasio aspek;
- warna dominan merah-oranye;
- resolusi dan kecerahan.

Pemeriksaan ini **memperingatkan, bukan menolak**: hasil tetap dikembalikan, tetapi
`looks_like_fundus=false` dan demo menampilkan peringatan "hasil tidak dapat diandalkan". Ini
bukan detektor out-of-distribution yang sesungguhnya, hanya penyaring kasus yang jelas.

## 3. Docker

```bash
docker build -t katarak .
docker run -p 7860:7860 \
  -v $PWD/artifacts/v3_cnn_masked/model.pt:/models/model.pt:ro \
  -e KATARAK_MODEL_PATH=/models/model.pt katarak
```

Image memakai torch **CPU-only** dan berjalan sebagai UID 1000 (syarat HF Spaces), dengan
`HEALTHCHECK` ke `/health`. CI (`.github/workflows/ci.yml`, job `docker`) membuild image dan
menjalankan smoke test.

## 4. GitHub Pages: demo statis, model berjalan di browser

**Status: online** di https://hioslebeww.github.io/Projek-Katarak-Detection/ (model dari rilis
[`model-v3-cnn-masked`](https://github.com/HioSlebeww/Projek-Katarak-Detection/releases/tag/model-v3-cnn-masked)).

GitHub Pages hanya menyajikan file statis, jadi server Python (FastAPI/Gradio) tidak bisa
berjalan di sana. Solusinya: **inferensi dipindah ke browser pengunjung** dengan ONNX Runtime Web
(WebAssembly). Tidak ada server inferensi, biaya nol, dan **gambar tidak pernah meninggalkan
perangkat pengguna**.

```
model.pt ──katarak export-onnx──► model.onnx (prob + Grad-CAM di dalam graph) + model.json
web/js/preprocess.js  (port preprocessing OpenCV → JS, diuji identik)
ONNX Runtime Web (WASM, di-vendor dari npm)  ──►  _site/  ──►  GitHub Pages
```

**Grad-CAM tanpa backprop.** Runtime browser hanya menjalankan forward. Untuk EfficientNet,
feature map terakhir langsung masuk *global average pooling* lalu satu `Linear`. Akibatnya
gradien logit terhadap feature map konstan (`w_k / HW`) dan Grad-CAM = CAM `ReLU(Σ w_k·A_k)`.
CAM ini dihitung di dalam graph ONNX (`katarak/deep/export.py`). Saat ekspor, paritasnya
dicek otomatis terhadap Grad-CAM berbasis gradien: selisih maks. 4×10⁻⁵.

**Verifikasi** (model `v3_cnn_masked`):

| Cek | Hasil |
|---|---|
| Preprocessing JS vs OpenCV (5 ukuran/bentuk gambar, `tests/test_web.py`) | identik; maks. selisih 1 level pada < 0,01% piksel |
| `fundus_check` JS vs Python | identik (teks peringatan & statistik) |
| ONNX vs PyTorch, probabilitas | selisih ≤ 2×10⁻⁷ |
| Chromium headless, end-to-end (termasuk JPEG q75 via `<canvas>`) | p = 0,302 / 0,995 / 0,525 / 0,223 vs Python 0,3022 / 0,9946 / 0,5251 / 0,2229 |
| Latensi di browser (WASM, 1 thread) | model + Grad-CAM ±90–150 ms; unduh model 16,6 MB sekali (lalu di-cache) |

**Build lokal:**

```bash
pip install -e ".[export]"                       # torch + onnx + onnxruntime
./scripts/build_web.sh artifacts/v3_cnn_masked/model.pt   # → _site/ (±31 MB)
python -m http.server 8000 --directory _site     # buka http://localhost:8000
```

**Deploy (sekali saja):**
1. *Settings → Pages → Build and deployment → Source: **GitHub Actions***.
2. Merge ke `main` atau jalankan workflow **Demo (GitHub Pages)** secara manual. Workflow
   `.github/workflows/pages.yml` menjalankan langkah berikut:
   - memastikan `model.pt` ada di GitHub Release `model-v3-cnn-masked`. Pada run pertama
     rilisnya dibuat otomatis dari salinan di Google Drive (`MODEL_BOOTSTRAP_URL`), dengan
     SHA-256 diverifikasi;
   - menjalankan test paritas JS;
   - mengunduh model dari rilis dan mengekspor ONNX (paritas dicek);
   - men-deploy hasilnya.

   Demo tersedia di `https://hioslebeww.github.io/Projek-Katarak-Detection/`.
3. Sumber model lain bisa diset lewat *Settings → Secrets and variables → Actions →
   Variables*: `KATARAK_MODEL_URL` + `KATARAK_MODEL_SHA256`.

**Batasan dibanding server:**
- Pengunjung mengunduh ±31 MB pada kunjungan pertama (model + runtime WASM).
- Tanpa header COOP/COEP (tidak bisa diatur di Pages), WASM berjalan 1 thread.
- Encoder JPEG browser sedikit berbeda dari OpenCV, tetapi dampaknya pada probabilitas < 0,001
  pada uji di atas.
- **Bobot model menjadi publik** (bisa diunduh siapa pun), sama seperti rilis model mana pun.

## 5. Hugging Face Spaces (Docker Space)

**Tutorial langkah demi langkah (gratis, lewat browser): [TUTORIAL_DEPLOY.md](TUTORIAL_DEPLOY.md) §B.**

Ringkasnya, Space cukup berisi 2 file dari `deploy/hf_space/`:

- `README.md`: metadata Space (`sdk: docker`, `app_port: 7860`);
- `Dockerfile`: memasang paket dari GitHub (`ARG KATARAK_REF`, default `main`) dan menyetel
  `KATARAK_MODEL_URL` + `KATARAK_MODEL_SHA256` ke aset GitHub Release, sehingga model diunduh dan
  diverifikasi saat start. Tidak perlu menyalin kode atau Git LFS.

Job CI `hf-space` membangun Dockerfile ini dari commit yang diuji, lalu mengecek `/health`,
`/predict` (+ Grad-CAM) pada gambar contoh sintetis, dan halaman demo.

> 🔒 Bobot model sudah publik (GitHub Release), sedangkan lisensi AMDNet23 belum terverifikasi.
> Jangan menambahkan contoh gambar dataset ke demo.

## 6. Latensi CPU

`katarak benchmark --cnn artifacts/v3_cnn_masked/model.pt --glcm artifacts/v2_final/model.joblib`

Lingkungan: sandbox 2 vCPU x86-64, torch 1 thread, gambar 1024 px. End-to-end per gambar:
baca file → preprocessing → model. Data mentah:
[`reports/2026-11-28/v4_serving/benchmark_cpu.json`](../reports/2026-11-28/v4_serving/benchmark_cpu.json).

| Model | File | Parameter | Load | p50 | p95 |
|---|---|---|---|---|---|
| GLCM + RF (`v2_final`) | 0,4 MB | – | 0,12 s | **82 ms** | 83 ms |
| CNN EfficientNet-B0 (`v3_cnn_masked`) | 16,3 MB | 4,0 juta | 1,3 s | 152 ms | 189 ms |
| CNN + Grad-CAM | | | | 255 ms | 259 ms |

**Trade-off:** CNN sekitar 2× lebih lambat dan 40× lebih besar, tetapi menghapus keenam kesalahan
GLCM di test. Latensi < 0,3 detik di CPU murah sudah cukup untuk demo interaktif. Langkah lanjut
yang bisa dilakukan: export ONNX/kuantisasi untuk perangkat yang lebih lemah.
