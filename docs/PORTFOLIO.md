# Bahan Portofolio: CV, LinkedIn, Artikel, Wawancara

Semua angka di sini berasal dari laporan di `reports/` dan model card. Kalau ada angka yang
berubah, perbarui juga di sini.

- Demo: https://hioslebeww.github.io/Projek-Katarak-Detection/
- Repo: https://github.com/HioSlebeww/Projek-Katarak-Detection

---

## 1. Poin CV

### Versi pendek (1 baris, untuk bagian *Projects*)

> **Cataract Detection from Fundus Images** (PyTorch, scikit-learn, ONNX, FastAPI) · Found and fixed
> dataset source bias that hid a 74% cross-source sensitivity behind 94.5% accuracy. EfficientNet-B0
> + Grad-CAM reached 140/140 on a locked test set; deployed as an in-browser demo.
> [demo](https://hioslebeww.github.io/Projek-Katarak-Detection/)

### Versi standar (3–4 bullet, direkomendasikan)

**Cataract Detection from Retinal Fundus Images** · Python, PyTorch, scikit-learn, OpenCV, ONNX,
FastAPI, Docker, GitHub Actions · [live demo](https://hioslebeww.github.io/Projek-Katarak-Detection/)

- Audited a public fundus dataset and found **source confounding**: the class was predictable at
  **93.7% from file metadata alone**, plus duplicate and patient leakage. Under cross-source
  evaluation, the thesis model's **sensitivity dropped from 94% to 74%**.
- Fixed it with patient-level re-splitting and cross-source image harmonization, raising
  cross-source sensitivity to **97%**. Selected models with nested patient-grouped CV and bootstrap
  CIs on a **locked test set** opened once.
- Fine-tuned **EfficientNet-B0**: **140/140** on the locked test (exact 95% CI ≥ 97.4%), fixing all 6
  errors of the classical model (McNemar p = 0.031). Tested a **Grad-CAM shortcut hypothesis** with an
  audit and a pre-registered ablation, which reduced source information in embeddings at no accuracy
  cost.
- Shipped it as a **FastAPI + Gradio Docker service** (152 ms/image on 2 vCPU) and a **static
  in-browser demo**: ONNX Runtime Web with Grad-CAM inside the ONNX graph, and preprocessing ported
  to JavaScript and tested against OpenCV. CI/CD runs 62 tests and deploys to GitHub Pages.

### Versi Bahasa Indonesia

**Deteksi Katarak dari Citra Fundus Retina** · Python, PyTorch, scikit-learn, OpenCV, ONNX, FastAPI,
Docker, GitHub Actions

- Mengaudit dataset fundus publik dan menemukan **bias sumber data**: kelas bisa ditebak **93,7% hanya
  dari metadata file**, serta ada duplikat dan kebocoran pasien. Pada evaluasi lintas sumber,
  sensitivity model skripsi turun dari 94% ke **74%**.
- Memperbaikinya dengan split ulang per pasien dan harmonisasi gambar lintas sumber, sehingga
  sensitivity lintas sumber naik ke **97%**. Pemilihan model memakai nested CV per pasien + CI
  bootstrap, dan **test set dikunci** lalu dibuka satu kali.
- Fine-tuning **EfficientNet-B0**: **140/140** di test terkunci (CI 95% exact ≥ 97,4%), memperbaiki
  keenam error model klasik. Hipotesis *shortcut* dari **Grad-CAM** diuji dengan audit dan ablation
  pra-registrasi.
- Deploy sebagai **REST API FastAPI + Docker** (152 ms/gambar di 2 vCPU) dan **demo di browser**
  (ONNX Runtime Web, Grad-CAM di dalam graph ONNX). CI/CD menjalankan 62 test dan deploy ke GitHub
  Pages.

### Kata kunci (untuk ATS / bagian *Skills*)

Machine Learning · Deep Learning · Computer Vision · Transfer Learning · PyTorch · scikit-learn ·
OpenCV · Explainable AI (Grad-CAM) · Model Evaluation · Cross-Validation · Data Leakage · Dataset
Bias · Statistical Testing (bootstrap CI, McNemar) · ONNX · FastAPI · Docker · CI/CD (GitHub
Actions) · MLOps · Medical Imaging

---

## 2. Post LinkedIn

Tips: lampirkan `docs/assets/demo.gif`, atau screen-record demo dari HP. Taruh link di post (atau
di komentar pertama bila jangkauan post dengan link terlihat turun).

### Bahasa Indonesia

> Skripsi saya dulu mendeteksi katarak dari foto retina dengan akurasi **94,5%**. Setelah saya
> bongkar ulang, ternyata angka itu menyembunyikan masalah besar. 👇
>
> Dataset-nya menyusun kelas "normal" dan "katarak" dari **sumber foto yang berbeda**. Akibatnya,
> kelas bisa ditebak **93,7% hanya dari metadata file**, tanpa melihat isi gambar sama sekali.
> Ketika model diuji pada sumber foto yang belum pernah dilihat, **1 dari 4 katarak terlewat**.
>
> Yang saya kerjakan:
> 🔍 Audit dataset: duplikat, pasien yang bocor antar split, dan *shortcut* sumber
> 🛠️ Split ulang per pasien + harmonisasi gambar → sensitivity lintas sumber **74% → 97%**
> 📏 Test set dikunci dan dibuka **satu kali** di akhir, dengan confidence interval
> 🧠 EfficientNet-B0 + Grad-CAM: **140/140** di test terkunci. Grad-CAM sempat memunculkan
> kecurigaan model "curang" lewat tepi masker kamera, lalu saya uji dengan audit dan ablation.
> Hasilnya: tepi masker penanda sumber, bukan kelas.
> 🚀 Demo yang berjalan **langsung di browser**: model ONNX + Grad-CAM, foto tidak diunggah ke server
>
> Pelajaran terbesar: **akurasi tinggi belum tentu berarti model belajar hal yang benar.**
> Pertanyaan yang lebih penting adalah "apa yang sebenarnya dipelajari model?"
>
> Keterbatasannya juga saya tulis terbuka: test berasal dari sumber yang sama, belum ada validasi
> eksternal, dan ini bukan alat diagnosis.
>
> 🌐 Demo: https://hioslebeww.github.io/Projek-Katarak-Detection/
> 💻 Kode, laporan, model card: https://github.com/HioSlebeww/Projek-Katarak-Detection
>
> #MachineLearning #DeepLearning #ComputerVision #ExplainableAI #MedicalImaging #DataScience

### English

> My undergraduate thesis detected cataracts from retinal photos with **94.5% accuracy**. When I
> revisited it, that number turned out to hide a big problem. 👇
>
> The dataset built its "normal" and "cataract" classes from **different source datasets**, so the
> label was predictable at **93.7% from file metadata alone**, without looking at the image. On a
> source the model had never seen, it **missed 1 in 4 cataracts**.
>
> What I did:
> 🔍 Audited the data: duplicates, patients leaking across splits, source shortcuts
> 🛠️ Patient-level re-split + image harmonization → cross-source sensitivity **74% → 97%**
> 📏 Locked test set opened **once**, reported with confidence intervals
> 🧠 EfficientNet-B0 + Grad-CAM: **140/140** on the locked test. Grad-CAM hinted at a camera-mask
> shortcut; an audit and an ablation showed it marks the source, not the class.
> 🚀 Shipped an **in-browser demo** (ONNX + Grad-CAM, no image leaves your device)
>
> Biggest lesson: **high accuracy doesn't mean the model learned the right thing.**
>
> Limits are documented: same-source test set, no external validation yet, not a diagnostic tool.
>
> 🌐 Demo: https://hioslebeww.github.io/Projek-Katarak-Detection/
> 💻 Code + model cards: https://github.com/HioSlebeww/Projek-Katarak-Detection

---

## 3. Draf artikel (Medium / LinkedIn Article / blog)

**Judul:** *Akurasi 95%, tapi apakah modelnya benar-benar melihat katarak?*
**Subjudul:** Membongkar ulang skripsi saya: dari shortcut dataset sampai demo di browser.

Panjang ±1.200 kata. Gambar yang disarankan ditandai **[gambar: …]**; semuanya ada di `docs/assets/`.

---

Skripsi saya mendeteksi katarak dari foto fundus (foto bagian dalam mata). Metodenya klasik:
fitur tekstur GLCM + Random Forest, dengan akurasi **94,5%**. Untuk skripsi, angka itu cukup
untuk lulus. Untuk portofolio ML, saya ingin tahu satu hal: *angka itu bisa dipercaya atau tidak?*

#### Langkah 1: jangan percaya angka, audit datanya

Dataset yang saya pakai (AMDNet23) adalah gabungan beberapa dataset publik. Saya menulis alat audit
sederhana untuk memeriksa tiga hal: duplikat, pasien yang muncul di train dan test sekaligus, dan
seberapa mudah kelas ditebak **tanpa melihat gambar**.

Hasilnya mengejutkan:

- **23 file duplikat** dan **37 pasien bocor** antara train dan validasi.
- Classifier yang hanya diberi **metadata file** (resolusi, ukuran file, format) menebak kelas
  dengan akurasi **93,7%**.

Penyebabnya: kelas *normal* kebanyakan berasal dari satu sumber (EyePACS), sedangkan *katarak* dari
sumber lain. Model tidak perlu belajar katarak. Cukup mengenali "foto ini dari kamera mana".

#### Langkah 2: uji yang benar-benar jujur

Saya merancang lima protokol evaluasi. Yang paling penting adalah **protokol lintas sumber**: latih
model tanpa sumber ODIR, lalu uji pada ODIR. ODIR dipilih karena itu satu-satunya sumber yang punya
foto normal **dan** katarak, sehingga "mengenali kamera" tidak lagi membantu.

**[gambar: fig_cross_source.png]**

Model skripsi saya: sensitivity **73,8%**. Artinya **1 dari 4 katarak terlewat** begitu model
bertemu sumber foto baru. Angka 94,5% di skripsi hanya berlaku untuk distribusi yang sama persis.

#### Langkah 3: perbaiki datanya, bukan hanya modelnya

Dua perbaikan memberi dampak terbesar:

1. **Split ulang per pasien.** Satu pasien hanya boleh ada di satu split. Ditambah dedup dan
   **test set yang dikunci**: tidak dilihat sampai keputusan akhir.
2. **Harmonisasi lintas sumber.** Semua foto di-crop ke area retina, di-resize ke 224 px, lalu
   dikompres ulang dengan kualitas JPEG yang sama. Tujuannya menghapus "sidik jari" kamera dan
   kompresi.

Sensitivity lintas sumber naik dari **74% → 97%**, dengan model yang sama.

Saya lalu membandingkan 6 algoritma klasik dengan nested cross-validation per pasien dan confidence
interval bootstrap. Selisih keenamnya hanya ±1 poin. Pelajarannya: **preprocessing jauh lebih
menentukan daripada pilihan algoritma.** Test set dibuka satu kali: **95,7% akurasi, 97,1%
sensitivity**. Angkanya mirip skripsi, tetapi kini bebas kebocoran dan tahan lintas sumber.

#### Langkah 4: deep learning, dan menanyai modelnya

Berikutnya EfficientNet-B0 (transfer learning, PyTorch). Lintas sumber: 100%. Angka setinggi itu
justru membuat saya curiga, jadi saya memakai **Grad-CAM** untuk melihat bagian gambar yang dipakai
model.

Pada beberapa foto katarak, Grad-CAM sering "panas" di sebuah **tonjolan kecil masker kamera** di
tepi lingkaran fundus. Satu-satunya error di data validasi juga punya tonjolan itu. Hipotesisnya:
model mengenali kamera, bukan katarak.

Daripada langsung percaya pada Grad-CAM, saya **mengujinya**:

- **Audit:** tonjolan itu hanya memprediksi kelas dengan AUC 0,55, hampir acak. Ia penanda kamera,
  bukan katarak.
- **Ablation yang aturannya ditulis sebelum eksperimen:** latih ulang dengan **masker lingkaran**
  yang membuang tepi kamera. Informasi sumber di embedding turun (probe AUC 0,956 → 0,920), dan
  performa tidak turun. Model ini yang dipilih.
- Error validasi tadi **tetap salah** walau tonjolannya dihapus. Hipotesis untuk kasus itu
  terbantah (fotonya buram dan beresolusi rendah).

**[gambar: fig_shortcut.png]**

Ada pelajaran tentang Grad-CAM juga. Setelah dimasker, sudut gambar bernilai nol untuk *semua*
foto, tetapi Grad-CAM katarak tetap panas di sudut. Itu bukan piksel sudut, melainkan fitur global:
katarak membuat **seluruh** foto berkabut. Grad-CAM adalah alat untuk membuat hipotesis, bukan bukti.

Test terkunci dibuka sekali lagi untuk model final: **140/140** benar. Keenam error model klasik
terselesaikan (McNemar p = 0,031).

**[gambar: fig_locked_test.png]**

#### Langkah 5: dari notebook ke produk

Model yang hanya hidup di notebook sulit dicoba orang lain. Jadi saya membuat:

- **REST API (FastAPI) + demo Gradio** dalam Docker, sekitar 150 ms per gambar di CPU 2 core.
- **Demo yang berjalan di browser** di GitHub Pages. Model diekspor ke ONNX dengan Grad-CAM *di
  dalam graph*. Untuk EfficientNet, Grad-CAM di layer terakhir setara dengan CAM, jadi tidak perlu
  backprop. Preprocessing di-port ke JavaScript dan diuji agar identik dengan OpenCV. Foto tidak
  pernah meninggalkan perangkat pengguna.
- **Pemeriksaan input.** Model tetap "yakin" pada gambar langit biru (p = 0,98 katarak!), jadi demo
  memberi peringatan bila gambar tidak tampak seperti fundus.

**[gambar: demo.gif]**

#### Yang belum terjawab

100% di 140 gambar **bukan** berarti model sempurna. Batas bawah CI 95%-nya 97,4%, dan test berasal
dari sumber yang sama dengan training. Langkah paling penting berikutnya adalah **validasi
eksternal** pada dataset dari kamera dan rumah sakit lain. Ini juga bukan alat diagnosis.

#### Pelajaran

1. **Audit data sebelum melatih model.** Bias dataset tidak terlihat dari akurasi.
2. **Rancang evaluasi yang bisa menggagalkan model.** Protokol lintas sumber mengungkap apa yang
   disembunyikan split acak.
3. **Kunci test set** dan tulis aturan pemilihan model sebelum melihat hasil.
4. **Explainability untuk membuat hipotesis, lalu uji hipotesisnya.**
5. **Tulis keterbatasan dengan jujur.** Rekruter dan reviewer menghargainya.

Kode, laporan, dan model card: https://github.com/HioSlebeww/Projek-Katarak-Detection
Demo: https://hioslebeww.github.io/Projek-Katarak-Detection/

---

## 4. Bahan wawancara

### Cerita 60 detik (STAR)

- **Situation:** skripsi deteksi katarak dengan akurasi 94,5%, tanpa pemeriksaan bias.
- **Task:** memastikan angka itu bisa dipercaya, lalu membuat model yang benar-benar generalisasi
  dan bisa dicoba orang.
- **Action:** audit data (shortcut metadata 93,7%, kebocoran) → protokol lintas sumber → split per
  pasien + harmonisasi → nested CV + test terkunci → CNN + Grad-CAM → uji hipotesis shortcut dengan
  ablation pra-registrasi → API, Docker, dan demo ONNX di browser dengan CI/CD.
- **Result:** sensitivity lintas sumber 74% → 97% (klasik) → 100% (CNN); test terkunci 140/140 (CI
  ≥ 97,4%); demo publik; keterbatasan terdokumentasi.

### Pertanyaan yang kemungkinan muncul

| Pertanyaan | Inti jawaban |
|---|---|
| "100%? Pasti overfit/bocor." | Test dikunci, split per pasien, dedup, dibuka sekali. CI exact ≥ 97,4%. Tetapi test sesumber, jadi validasi eksternal adalah langkah berikutnya. |
| Kenapa sensitivity, bukan akurasi? | Di skrining, katarak yang terlewat (FN) lebih mahal daripada rujukan yang tidak perlu (FP). |
| Kenapa test dibuka dua kali? | GLCM dan CNN dipilih terpisah dengan aturan di data dev. Perbandingan di test bersifat deskriptif, dan ini ditulis di model card. |
| Bagaimana tahu Grad-CAM benar? | Tidak tahu dari Grad-CAM saja. Itu sebabnya hipotesisnya diuji dengan audit (AUC notch 0,55) dan ablation, plus kontrol "sudut nol tapi CAM panas". |
| Kenapa GLCM vs CNN? | GLCM baseline interpretable dan ringan (0,4 MB, 82 ms). CNN memperbaiki 6 error (McNemar p = 0,031), tetapi 40× lebih besar. Pilihan tergantung kebutuhan deploy. |
| Kalau di-deploy di klinik? | Validasi eksternal, kalibrasi probabilitas, deteksi OOD yang sebenarnya, monitoring drift, threshold dipilih bersama klinisi, dan human-in-the-loop. |
| Kenapa ONNX di browser? | Gratis (GitHub Pages), privasi (foto tidak diunggah), tanpa server. Trade-off: model 16,6 MB diunduh sekali. |

---

## 5. Checklist profil GitHub

- [ ] **Pin** repo ini di profil GitHub (Profile → Customize your pins).
- [ ] Isi *About* repo: deskripsi singkat, website = link demo, topics (`machine-learning`,
      `deep-learning`, `computer-vision`, `pytorch`, `grad-cam`, `onnx`, `medical-imaging`,
      `explainable-ai`, `fastapi`, `github-pages`).
- [ ] *Social preview* (Settings → General): screenshot demo, supaya link terlihat menarik saat
      dibagikan.
- [ ] Tambahkan link demo + repo di CV, LinkedIn (*Featured*), dan profil README GitHub.
