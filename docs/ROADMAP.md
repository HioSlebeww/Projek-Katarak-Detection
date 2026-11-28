# Roadmap portofolio ML Engineer / Data Scientist

## Positioning

**Judul yang disarankan:** *Reproducible Cataract Image Classification: Classical
Texture Features to a Deployed Research Demo*.

Nilai jual bukan sekadar "akurasi tinggi", melainkan kemampuan menjelaskan
masalah, menjaga integritas eksperimen, memilih model berdasarkan bukti, dan
mengirim sistem yang dapat dijalankan orang lain. GLCM + Random Forest tetap
berguna sebagai baseline yang murah dan mudah dianalisis; CNN adalah pembanding,
bukan syarat agar portofolio terlihat bagus.

**Estimasi:** 6–8 minggu paruh waktu, bukan tenggat pasti. Izin/akses dataset dapat
mengubah jadwal. MVP realistis: satu dataset terdokumentasi, split yang layak,
baseline + satu pembanding, evaluasi jujur, demo, test, README yang kuat.

## Tahap 0 — Sumber data dan fondasi (minggu 1)

**Sudah dimulai di repo**
- [x] Package `src/`, dependensi, konfigurasi, dan kontrak dataset.
- [x] Review notebook asli; pisahkan metrik historis dan hasil reproduksi.
- [x] Abaikan dataset, artifact, serta notebook mentah yang mengandung citra.

**Pekerjaan berikutnya**
- [ ] Konfirmasi hak penggunaan kode sumber dan dataset serta tujuan demo publik.
- [ ] Pilih satu sumber data; catat URL, versi, lisensi, modalitas, perangkat,
      label definition, annotator, dan izin menampilkan sampel.
- [ ] Dokumentasikan apakah tersedia `patient_id`, pasangan mata, dan sumber citra.
- [ ] Buat manifest terdeidentifikasi dan skrip download/checksum jika diizinkan.
- [ ] Audit gambar corrupt, exact/near-duplicates, distribusi kelas, resolusi,
      serta potensi label yang tercampur atau multi-penyakit.
- [ ] Tetapkan train/valid/test berbasis pasien (dan source bila relevan); jika
      patient_id tidak tersedia, jelaskan keterbatasan, jangan menebak dari nama file.

**Selesai bila:** ada data card, manifest split yang dapat dibuat ulang, tidak ada
pasien yang diketahui melintasi split, dan izin penggunaan jelas. Data medis
mentah tetap di luar Git. Jika dataset asli tak tersedia, gunakan dataset baru
dengan catatan bahwa hasil tidak dapat dibandingkan langsung dengan notebook.

## Tahap 1 — Reproduksi baseline (minggu 2)

**Sudah tersedia**
- [x] CLI train/evaluate/predict dengan preprocessing yang sama.
- [x] Default empat fitur GLCM + RF 100 pohon/seed 42.
- [x] Metadata versi/config, manifest SHA-256, dan laporan evaluasi JSON.
- [x] Test sintetis, validasi config, serta exact-file overlap guard.
- [x] Workflow CI untuk lint, format, dan test (perlu verifikasi run remote).

**Pekerjaan berikutnya**
- [ ] Jalankan pipeline pada data nyata yang sudah diaudit; catat commit/run ID.
- [ ] Jika split lama tersedia, reproduksi hasil historis sebagai eksperimen
      terpisah. Jika tidak sama, laporkan perbedaan, jangan mengejar angka lama.
- [ ] Simpan konfigurasi immutable per run, waktu train, latensi inferensi, ukuran
      artifact, dan snapshot lingkungan; jangan menimpa eksperimen sebelumnya.
- [ ] Tambah export fitur CSV + feature schema jika diperlukan untuk EDA/cache.
- [ ] Buat EDA notebook yang mengimpor package, bukan menduplikasi fungsi.

**Selesai bila:** orang lain dengan akses data dapat menjalankan tiga perintah
utama; jumlah sampel/fitur dan hasil model konsisten di lingkungan yang sama;
tidak ada target label yang masuk feature matrix; hasil baru diberi asal run.

## Tahap 2 — Eksperimen ilmiah terkontrol (minggu 3–4)

Urutan agar biaya dan nilai pembelajaran terjaga:
1. `DummyClassifier` untuk sanity baseline.
2. GLCM 4 fitur + Random Forest (baseline utama).
3. GLCM + Logistic Regression/SVM; scaling **dalam sklearn Pipeline**, fit hanya
   pada train fold. Jangan scaling seluruh data sebelum cross-validation.
4. Ablation: distance `[1, 2, 4]`, angle `[0, π/4, π/2, 3π/4]`, levels 32/64/256,
   dissimilarity/ASM; entropy opsional dengan definisi dan test yang jelas.
5. RandomizedSearchCV/Optuna dengan anggaran terbatas. Gunakan stratified grouped
   CV menurut pasien; jumlah fold disesuaikan jumlah pasien minoritas. Seed tetap.
6. Satu transfer-learning CNN ringan (misalnya MobileNet), **opsional setelah
   baseline benar**. Gunakan split, modalitas, dan label yang sama; augmentasi
   hanya di train. Hindari CNN dari nol pada dataset kecil.

**Protokol:** tuning hanya di train/CV; valid untuk keputusan kandidat,
kalibrasi/threshold dengan pemisahan yang benar; test dikunci sampai desain
selesai. Primary metric yang disarankan macro-F1; tampilkan sensitivity dan
specificity bersama supaya trade-off terlihat. Threshold 0.5 hanyalah baseline,
bukan keputusan klinis. Jangan memilih threshold berdasarkan test.

**Template hasil (kosong sampai eksperimen nyata)**

| Run | Model/fitur | Split/versi | CV macro-F1 mean±std | Valid sensitivity/specificity | Waktu train | Latensi* |
|---|---|---|---|---|---|---|
| TBD | Dummy | TBD | — | — | — | — |
| TBD | GLCM-4 + RF | TBD | — | — | — | — |
| TBD | GLCM diperluas + RF | TBD | — | — | — | — |
| TBD | CNN transfer learning (opsional) | TBD | — | — | — | — |

\*Sertakan perangkat, batch size, warm-up, dan apakah preprocessing dihitung.
Nilai std antar-fold bukan confidence interval. Untuk test, laporkan bootstrap
confidence interval berbasis pasien bila ID tersedia, berikut jumlah sampelnya.

**Selesai bila:** perbandingan memakai protokol setara, budget tuning tercatat,
ada penjelasan mengapa model final dipilih (termasuk bila model sederhana menang).
Tidak wajib mengalahkan angka 94,53% notebook lama.

## Tahap 3 — Analisis error dan interpretabilitas (minggu 4–5)

- [ ] Confusion matrix, ROC/PR curve, per-class metrics; soroti false negatives.
- [ ] Analisis kegagalan berdasarkan kualitas citra, source/perangkat, resolusi,
      dan subgroup yang tersedia serta boleh dipakai; jangan membuat klaim fairness
      bila atribut/jumlah sampel tidak memadai.
- [ ] Permutation importance pada data evaluasi yang tepat; jelaskan fitur
      tekstur, bukan klaim hubungan sebab-akibat atau lokasi penyakit.
- [ ] Periksa apakah model belajar border, watermark, brightness, atau sumber data.
- [ ] Reliability diagram/Brier score dan kalibrasi jika probabilitas ditampilkan;
      calibration data terpisah dari final test.
- [ ] Uji shift eksternal bila dataset lain kompatibel dan berizin. Jika tidak
      tersedia, tulis sebagai keterbatasan, bukan hasil yang diasumsikan.
- [ ] Update model card dengan intended use, domain input, exclusions, serta limitasi.

**Selesai bila:** ada laporan error dengan contoh yang boleh dipublikasikan,
hipotesis penyebab, dan tindak lanjut. Jangan mengubah model berdasarkan test
berulang-ulang tanpa mendeklarasikan protokol evaluasi baru.

## Tahap 4 — Demo dan deployment (minggu 5–6)

**Rekomendasi MVP: Streamlit**, karena tujuan utama memperlihatkan kerja ML,
bukan menghabiskan waktu membuat frontend. FastAPI bisa menjadi extension bila
menargetkan ML Engineer berorientasi serving; tidak perlu dua stack sekaligus.

- [ ] Upload citra **dengan modalitas yang sesuai dataset**, bukan sembarang foto
      mata dari kamera ponsel. Tampilkan batasan input secara jelas.
- [ ] Validasi ukuran byte, pixel count, format/decode; batasi resource dan hapus
      file sementara. Gambar valid bukan berarti citra mata/in-domain.
- [ ] Tampilkan preview, grayscale, feature values, label, dan probabilitas model
      dengan keterangan belum dikalibrasi jika memang belum.
- [ ] Tampilkan versi model, ringkasan dataset/hasil, dan disclaimer sebelum upload.
- [ ] Jangan simpan/log citra pasien atau file upload; sediakan gambar contoh
      berizin agar recruiter tidak perlu memakai data pribadi.
- [ ] Cache artifact tepercaya; **jangan izinkan upload joblib/pickle**.
- [ ] Dockerfile ringan, non-root, dependency snapshot, smoke test startup dan
      inference; jangan bundel data latih ke image.
- [ ] Pilih satu host: Streamlit Community Cloud atau Hugging Face Spaces.
      Verifikasi kebijakan data, kapasitas, biaya, dan cold-start saat implementasi.
- [ ] Uji fresh deploy, broken image, unsupported image, missing artifact, limit
      upload, dan tidak ada penyimpanan upload. Jika menyediakan API, tambahkan
      schema request/response, health endpoint, timeout/rate limit.

**Selesai bila:** ada URL demo yang diuji dari browser lain, sample berizin,
Docker dapat dijalankan ulang, dan demo tidak memberi kesan diagnosis medis.
Jangan rilis prediksi dummy seolah model sudah terlatih.

## Tahap 5 — Kemasan portofolio (minggu 7–8 atau paralel)

- [ ] README singkat berbahasa Inggris (atau bilingual): masalah, pendekatan,
      sumber data, arsitektur, cara reproduce, hasil, limitasi, demo, screenshot.
- [ ] Data card + model card yang terisi; eksperimen terpilih dengan config/run ID.
- [ ] Test dan CI hijau, panduan kontribusi, lisensi yang benar-benar disetujui.
- [ ] Rekaman demo 60–90 detik dan technical write-up singkat.
- [ ] Studi kasus: "Mengapa patient-level split lebih penting daripada menambah CNN".
- [ ] Bedakan kontribusi notebook asal vs pekerjaan pengembangan Anda.

**Narasi CV setelah ada bukti, bukan sekarang:**
> Mengembangkan pipeline klasifikasi citra katarak reproducible menggunakan GLCM
> dan Random Forest; membandingkan [N] model dengan [protokol split], mencapai
> [metrik pada split tertentu], serta men-deploy demo dengan automated tests/CI.

Isi placeholder hanya dari hasil nyata. Hindari istilah "AI diagnosis katarak
akurat 95%" tanpa definisi split, data, dan batasan.

## Fokus sesuai lowongan

| Target | Bukti yang didahulukan |
|---|---|
| Data Scientist | EDA, provenance data, CV/tuning, ablation, error analysis, trade-off metrik |
| ML Engineer | Semua integritas evaluasi di atas + package, tests, artifacts/versioning, serving, Docker, latency |

MLflow, DVC, monitoring drift, dan model registry adalah extension setelah MVP.
Kubernetes, microservices, atau banyak framework sekaligus belum diperlukan.

## Langkah terdekat yang paling bernilai

1. Konfirmasi **sumber/lisensi dataset** dan metadata pasien. Ini blocker utama;
   tidak perlu menghubungkan/membagikan seluruh Drive atau data pasien.
2. Siapkan manifest dan audit split; jalankan baseline lewat package.
3. Isi tabel eksperimen nyata sebelum memilih apakah perlu fitur tambahan/CNN.
4. Bangun demo dari model yang dievaluasi dan dokumentasikan keterbatasannya.
