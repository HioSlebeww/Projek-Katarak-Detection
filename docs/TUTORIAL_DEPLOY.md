# Tutorial Deploy Gratis (Langkah demi Langkah)

Ada dua cara deploy yang **gratis dan tanpa kartu kredit**. Keduanya saling melengkapi:

| | **A. GitHub Pages** | **B. Hugging Face Spaces** |
|---|---|---|
| Isi | Demo web statis, model berjalan **di browser** pengunjung | **REST API** (FastAPI, `/docs`) + demo **Gradio**, model berjalan di server |
| Status | ✅ **Sudah online**: https://hioslebeww.github.io/Projek-Katarak-Detection/ | Belum: ikuti langkah B (±15 menit) |
| Biaya | Gratis | Gratis (hardware *CPU basic*) |
| Kelebihan | Cepat, selalu aktif, privasi (foto tidak diunggah) | Ada API yang bisa dipanggil aplikasi lain; Grad-CAM dari PyTorch asli |
| Keterbatasan | Hanya file statis, tanpa API | Tidur bila lama tidak dikunjungi, bangun ±1–2 menit saat dibuka |
| Cocok untuk | Link di CV/LinkedIn | Menunjukkan skill backend/MLOps ke rekruter |

> Pilih **A** saja kalau hanya butuh demo yang bisa dicoba. Tambahkan **B** kalau ingin menunjukkan
> API yang berjalan sungguhan.

---

## A. GitHub Pages (sudah online)

Demo ini sudah ter-deploy otomatis. Yang perlu diketahui hanya cara memperbarui dan memeriksanya.

### Cara kerjanya

Setiap ada push ke `main` yang menyentuh `web/`, `src/katarak/deep/`, `scripts/build_web.sh`,
`pyproject.toml`, atau workflow-nya, GitHub Actions menjalankan **Demo (GitHub Pages)**:

1. Mengunduh `model.pt` dari GitHub Release `model-v3-cnn-masked`, lalu memverifikasi SHA-256.
2. Mengekspor model ke ONNX (Grad-CAM di dalam graph) dan mengecek paritasnya dengan PyTorch.
3. Membangun folder `_site/` dan men-deploy-nya ke Pages.

### Memperbarui demo

- **Ubah tampilan/teks:** edit file di `web/` (mis. `web/index.html`), lalu merge ke `main`.
  Demo ter-update sendiri dalam ±3–5 menit.
- **Deploy ulang manual:** tab **Actions** → **Demo (GitHub Pages)** → **Run workflow** → `main`.
- **Cek status:** tab **Actions**. Centang hijau di job `build` dan `deploy` berarti sudah online.
  Kalau perubahan belum terlihat di browser, tekan Ctrl+F5 (cache).

### Kalau repo di-fork / dipindah ke akun lain

1. **Settings → Pages → Build and deployment → Source: GitHub Actions**.
2. **Actions** → aktifkan workflow → jalankan **Demo (GitHub Pages)**.
3. Alamatnya menjadi `https://<username>.github.io/<nama-repo>/`.

Detail teknis: [DEPLOY.md §4](DEPLOY.md).

---

## B. Hugging Face Spaces: API + demo Gradio (gratis)

Space hanya perlu **2 file**, dan keduanya bisa dibuat langsung di browser, tanpa git dan tanpa
mengunggah model:

- `README.md`: metadata Space (judul, `sdk: docker`, port);
- `Dockerfile`: memasang kode langsung dari repo GitHub ini, dan model diunduh dari GitHub Release
  saat start (SHA-256 diverifikasi).

Dockerfile ini diuji end-to-end di CI (job `hf-space`: build → unduh model → `/predict`).

### Langkah 1: buat akun

Daftar di https://huggingface.co/join (gratis), lalu verifikasi email. Space tidak bisa dibuat
sebelum email terverifikasi.

### Langkah 2: buat Space baru

Buka https://huggingface.co/new-space, lalu isi:

| Kolom | Isi |
|---|---|
| Space name | `deteksi-katarak` (bebas) |
| License | `mit` |
| Select the Space SDK | **Docker** → template **Blank** |
| Space hardware | **CPU basic · 2 vCPU · 16 GB · FREE** |
| Visibility | **Public** (supaya bisa dibuka rekruter) |

Klik **Create Space**.

### Langkah 3: tambahkan `Dockerfile`

1. Di halaman Space: tab **Files** → **+ Add file** → **Create a new file**.
2. Nama file: `Dockerfile` (huruf D besar, tanpa ekstensi).
3. Salin **seluruh isi**
   [`deploy/hf_space/Dockerfile`](https://github.com/HioSlebeww/Projek-Katarak-Detection/blob/main/deploy/hf_space/Dockerfile)
   (tombol *Copy raw file* di GitHub), lalu tempel.
4. Klik **Commit new file to `main`**.

### Langkah 4: ganti `README.md`

1. Tab **Files** → klik `README.md` → **Edit**.
2. Hapus semua isinya, lalu tempel isi
   [`deploy/hf_space/README.md`](https://github.com/HioSlebeww/Projek-Katarak-Detection/blob/main/deploy/hf_space/README.md).
3. **Commit changes to `main`**.

> ⚠️ Bagian paling atas di antara dua baris `---` wajib ada, terutama `sdk: docker` dan
> `app_port: 7860`. Tanpa itu Space tidak tahu port aplikasi dan akan terus *Starting*.

### Langkah 5: tunggu build

Klik tab **App** (atau ikon **Logs**). Status berubah: **Building** → **Starting** → **Running**.

- Build pertama ±5–10 menit (memasang PyTorch CPU + Gradio).
- Saat start, log menampilkan unduhan `model.pt` (16 MB) dari GitHub Release.
- Setelah **Running**, tab **App** menampilkan demo Gradio: unggah foto fundus → prediksi,
  probabilitas, dan Grad-CAM.

### Langkah 6: coba API-nya

Ganti `<username>` dengan username Hugging Face Anda:

- Demo: `https://huggingface.co/spaces/<username>/deteksi-katarak`
- Dokumentasi API (Swagger): `https://<username>-deteksi-katarak.hf.space/docs`
- Cek kesehatan: `https://<username>-deteksi-katarak.hf.space/health`

Dari terminal (unduh dulu contoh gambar buatan
[`web/examples/fundus_sintetis.jpg`](https://github.com/HioSlebeww/Projek-Katarak-Detection/blob/main/web/examples/fundus_sintetis.jpg)):

```bash
curl -F file=@fundus_sintetis.jpg \
  "https://<username>-deteksi-katarak.hf.space/predict"
# {"label": "normal", "prob_cataract": 0.302182, ...}
# tambahkan ?gradcam=true untuk menyertakan gambar Grad-CAM (PNG base64)
```

### Langkah 7: pasang link-nya

- Tambahkan link Space ke README GitHub, CV, dan LinkedIn (bagian *Featured*).
- Di halaman Space bisa ditambahkan link balik ke repo GitHub (sudah ada di `README.md` Space).

### Memperbarui Space

Dockerfile memasang kode dari branch `main` (`ARG KATARAK_REF=main`). Docker menyimpan cache
layer, jadi perubahan di GitHub **tidak otomatis** masuk ke Space. Untuk menarik kode terbaru:
**Settings** Space → **Factory rebuild**.

Agar Space stabil dan tidak ikut berubah saat `main` berubah, ganti `main` di baris
`ARG KATARAK_REF=main` dengan SHA commit atau tag tertentu.

### Alternatif: lewat git (opsional)

```bash
git clone https://huggingface.co/spaces/<username>/deteksi-katarak
cd deteksi-katarak
cp ../Projek-Katarak-Detection/deploy/hf_space/{Dockerfile,README.md} .
git add . && git commit -m "Deploy deteksi katarak" && git push
# password = access token Hugging Face (Settings → Access Tokens, izin "write")
```

### Batasan versi gratis

- Space **tidur** setelah beberapa waktu tanpa pengunjung (±48 jam). Saat dibuka lagi, Space bangun
  otomatis dalam ±1–2 menit. Sebelum wawancara, buka link-nya dulu supaya sudah aktif.
- CPU 2 core: ±150 ms per gambar, ±250 ms dengan Grad-CAM (lihat [DEPLOY.md §6](DEPLOY.md)).
- Space publik: siapa pun bisa memakai API-nya. Untuk demo portofolio hal ini wajar.

---

## C. Menjalankan di komputer sendiri (gratis, untuk uji coba)

Dengan Docker (memakai Dockerfile yang sama dengan Space):

```bash
docker build -t katarak-space deploy/hf_space
docker run -p 7860:7860 katarak-space
# buka http://localhost:7860 (demo) dan http://localhost:7860/docs (API)
```

Tanpa Docker (Python 3.10+):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[serve]"
export KATARAK_MODEL_URL=https://github.com/HioSlebeww/Projek-Katarak-Detection/releases/download/model-v3-cnn-masked/model.pt
export KATARAK_MODEL_SHA256=61f89bf41ec9fcf7063629e9698d6f4339394564ef32a38a9f0ce52477a96dbc
katarak serve --preload    # http://localhost:7860
```

---

## Troubleshooting

| Gejala | Penyebab & solusi |
|---|---|
| Space lama di **Starting** lalu error | `app_port: 7860` hilang dari `README.md` Space (Langkah 4). |
| **Build error** di log | Pastikan nama file persis `Dockerfile` dan isinya tersalin utuh. Klik **Factory rebuild**. |
| Log: `SHA-256 model tidak cocok` | File model di Release berubah. Samakan `KATARAK_MODEL_SHA256` dengan checksum file rilis. |
| Log: gagal mengunduh model | Release harus publik; cek URL `KATARAK_MODEL_URL` di Dockerfile bisa dibuka di browser. |
| Demo terbuka tapi lambat sekali pertama kali | Space baru bangun dari tidur / model sedang dimuat. Tunggu ±1 menit. |
| Kode baru belum muncul di Space | Cache Docker: **Settings → Factory rebuild**. |
| Demo Pages tidak berubah setelah merge | Cek tab **Actions**; tekan Ctrl+F5 di browser. |
| Demo Pages: "Model gagal dimuat" | Browser lama/tanpa WebAssembly. Coba Chrome/Edge/Firefox terbaru. |

> ⚠️ Kedua demo memakai bobot model publik dan **bukan alat diagnosis medis**. Jangan menambahkan
> foto dari dataset ke demo, karena lisensi AMDNet23 belum terverifikasi.
