# Kontrak dataset

Dataset **belum disertakan**. Angka 800 train / 201 valid tertera di output
notebook yang sudah dibaca, bukan data yang sudah diaudit atau persyaratan loader.

```text
data/
  train/
    normal/
    cataract/
  valid/
    normal/
    cataract/
  test/             # tahap selanjutnya: test final yang dikunci
    normal/
    cataract/
```

- Format: JPG/JPEG, PNG, BMP, TIF/TIFF; subfolder dalam kelas didukung.
- Kedua kelas wajib terisi pada train dan evaluasi. Direktori kelas lain ditolak.
- Label tetap: `normal=0`, `cataract=1` (positive class).
- Gambar corrupt menghentikan proses; jangan diam-diam mengubah jumlah sampel.
- File identik (SHA-256) di dalam split ditolak; train vs evaluasi dicek saat evaluasi.
  Ini **bukan** deteksi pasien sama, near-duplicate, atau file re-encode.
- Dataset, fitur individual, dan metadata pasien jangan di-commit. Manifest keluaran
  memuat path relatif dan hash; periksa privasi sebelum membagikannya.

## Sebelum memilih dataset publik

Catat URL sumber, versi/tanggal akses, lisensi, izin redistribusi, modalitas
(fundus/slit-lamp/foto eksternal), alat, unit label, annotator, dan distribusi kelas.
Jangan mencampur modalitas tanpa analisis. Normal vs cataract tidak setara dengan
normal vs seluruh penyakit mata. Pastikan penggunaan untuk ML diizinkan.

Belum ada downloader otomatis: sumber serta lisensi belum dipilih/diverifikasi.
Setelah disepakati, tambahkan skrip download dengan checksum, versi, dan instruksi
persetujuan akses; jangan mengandalkan Drive pribadi.

## Split yang aman

Gunakan manifest lokal `image_path, patient_id, eye_id, source, label, split`
(dengan identifier terdeidentifikasi). Semua gambar milik pasien yang sama,
termasuk kedua mata/kunjungan, harus di split yang sama. Jika patient_id tidak
tersedia, laporkan keterbatasannya; jangan mengklaim patient-level validation.

Deduplicasi sebelum split; fit preprocessing berbasis statistik dan tuning hanya
pada train. Grouped CV di train, valid untuk pemilihan kandidat/threshold, test
untuk satu evaluasi final. Jangan tuning berdasarkan hasil test. Implementasi
awal ini memakai folder split yang Anda siapkan, **belum membuat grouped split**.
