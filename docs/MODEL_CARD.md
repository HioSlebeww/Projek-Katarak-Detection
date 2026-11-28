# Model card — baseline GLCM + Random Forest

## Status

**Implementasi baseline tersedia; artifact model terlatih pada data nyata belum
tersedia di repo.** Dokumen ini kartu awal, bukan kartu model tervalidasi.

## Intended use

Edukasi dan portofolio: mempelajari klasifikasi tekstur citra mata, reproducible
ML experiments, evaluasi dan deployment demo riset. Pengguna sasaran developer,
recruiter, dan peneliti yang memahami keterbatasannya.

**Tidak untuk:** diagnosis/skrining klinis, triase, keputusan terapi, penilaian
kesehatan mandiri, atau menyimpulkan mata sehat dari label `normal`. Klasifikasi
biner tidak mencakup seluruh penyakit mata. Gambar di luar domain tetap diberi
kelas oleh model; belum ada mekanisme penolakan/OOD detection.

## Input dan metode

- Satu gambar yang dapat dibaca OpenCV. Modalitas klinis yang sesuai belum bisa
  ditetapkan sebelum provenance dataset diverifikasi; jangan mengklaim support
  foto mata biasa dari kamera ponsel.
- Resize 128×128 (INTER_LINEAR), grayscale, GLCM symmetric/normalized, default
  distance 1 / angle 0 radian / 256 levels.
- Contrast, correlation, energy, homogeneity → Random Forest 100 pohon / seed 42.
- Label: 0 normal, 1 cataract. Cataract jika `P(cataract) > 0.5`; tie memilih normal.
- Probabilitas belum dikalibrasi, bukan tingkat kepastian medis. Threshold belum
  dioptimalkan maupun divalidasi untuk kebutuhan klinis.

## Data

- Source, lisensi, karakteristik pasien, perangkat, modalitas, annotator: **TBD**.
- Notebook historis mencatat 800 train (400/kelas), 201 valid (101/100).
- Dataset belum diperiksa langsung, tidak dibundel dengan repo.
- Patient-level split, near-duplicate audit dan representativitas: **belum**.
- Guard SHA-256 hanya menangkap file ber-byte identik, bukan re-encode atau
  kunjungan/mata berbeda dari pasien sama.

## Evaluasi

- Historis notebook: accuracy 94,53%, precision 94,95%, recall 94,00%, F1 94,47%.
  Confusion matrix `[[96,5],[6,94]]` pada validation, **bukan hasil reproduksi**.
- Package pada data nyata: **belum ada hasil**.
- Test kode memakai gambar sintetis untuk memeriksa fungsi, bukan performa medis.
- CI, evaluasi lintas perangkat/sumber, subgroup fairness, calibration, confidence
  interval, dan external clinical validation tidak boleh diasumsikan telah selesai.
  Workflow CI ada, tetapi hasil run remote perlu dicek terpisah.

## Risiko & batasan

Dataset kecil/terkurasi dapat memberi estimasi terlalu optimistis; distribusi
pasien nyata bisa berbeda. Tekstur dipengaruhi resolusi, pencahayaan, kompresi,
border, watermark, dan perangkat. Model dapat belajar confounder, bukan penyakit.
False negative/positive berisiko merugikan jika digunakan di luar konteks edukasi.
Importance fitur tidak membuktikan sebab-akibat atau lokasi patologi.

Sebelum demo publik, pastikan hak penggunaan citra, persetujuan yang relevan,
privasi upload (tidak disimpan/log), kontrol ukuran/format input, dan disclaimer
jelas. Jangan menerima artifact joblib dari pengguna: format tersebut dapat
mengeksekusi kode saat dimuat.

## Yang harus diisi sebelum rilis demo

- [ ] Data card (source/versi/lisensi/modalitas) dan input yang didukung.
- [ ] Protokol split, patient disjointness atau keterbatasan bila ID tidak tersedia.
- [ ] Model/run ID, commit, environment snapshot, timestamp training, seed.
- [ ] Per-class metrics, confusion matrix, sensitivity/specificity, PR/ROC,
      analisis error, status kalibrasi, dan batasan subgroup.
- [ ] Hasil final test yang tidak digunakan tuning, serta estimasi ketidakpastian.
- [ ] Privacy/retention policy demo, contoh berizin, dan URL demo yang diuji.
- [ ] Pemilik/maintainer, versi kartu, tanggal revisi dan lisensi yang disetujui.
