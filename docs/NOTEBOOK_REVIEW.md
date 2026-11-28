# Review notebook sumber

**Tanggal review:** 28 November 2026. **Metode:** membaca JSON notebook melalui
koneksi Google Drive, meninjau source cell dan output teks yang tersimpan;
**tidak menjalankan ulang notebook atau mengakses datasetnya**.

- File: `Skripsi_Didik_Prihantoro_50422422.ipynb` (26 cell).
- Referensi: https://colab.research.google.com/drive/1GdyQ8qhnQY46K3ailrv2BPMU4SmWSwwE?usp=sharing
- Atribusi sesuai informasi pemilik: **4IA12_Didik Prihantoro**.
- Akses halaman web awal memunculkan login/401; konektor Drive kemudian berhasil
  membaca file. Notebook mentah disimpan lokal di folder yang diabaikan Git karena
  mengandung output citra dan path pribadi. Tidak ada perubahan pada file Drive.

Nomor cell di bawah **1-based**, termasuk satu cell kosong (cell 24).

## Yang terkonfirmasi

| Cell | Temuan |
|---|---|
| 1–3 | Instalasi pip, import, mount Drive; path `/content/drive/MyDrive/datasets/train` dan `valid` |
| 4 | `cv2.imread` → resize 128×128 → BGR2GRAY → GLCM distance 1, angle 0, levels 256, symmetric/normed |
| 4 | Urutan fitur contrast, correlation, energy, homogeneity |
| 5, 7 | Loader memakai `os.listdir` tanpa sorting; gambar gagal dibaca bisa dilewati |
| 8, 12 | Output 800 train / 201 valid; training 400 normal + 400 cataract |
| 15 | CSV menambahkan kolom `label` langsung ke `X_train` / `X_valid` |
| 16 | RF 100 pohon, seed 42; `label` di-drop saat fit (tidak terlihat target-column leakage di sini) |
| 17 | Prediksi per sampel dan pengelompokan benar/salah; menghitung probabilitas tetapi tidak menampilkannya |
| 18–21 | Evaluasi validasi dan confusion matrix; `label` juga di-drop saat predict |
| 22–23 | Simpan model joblib ke `.pkl`, helper prediksi satu gambar |
| 25–26 | Contoh prediksi; warning feature names karena inference array, sedangkan fit memakai DataFrame |

### Hasil yang tersimpan (historis)

- Accuracy 94,53%, precision 94,95%, recall 94,00%, F1 94,47%.
- Validasi: 101 normal, 100 cataract.
- Confusion matrix, urutan normal/cataract: `[[96, 5], [6, 94]]`.
- Ini output tersimpan dari lingkungan asal; konsistensi dengan dataset/model
  saat ini dan reproducibility **belum dibuktikan**. Jangan menganggapnya test
  independen atau hasil pipeline baru.

## Risiko dan tindak lanjut

1. **Asal/lisensi/modalitas dataset tidak dijelaskan dalam source yang ditinjau.**
   Minta referensi dataset dan deskripsi label, bukan menebak dari nama file.
2. **Tidak ada audit pasien/split/duplikasi yang terlihat.** File seperti
   `1_left.jpg` dan `1055_left.jpeg` menjadi alasan memeriksa pasangan mata/pasien,
   tetapi **bukan bukti** ada overlap antar-split. Kesamaan nilai fitur pada
   beberapa baris output juga tidak membuktikan gambar identik.
3. **Validasi satu split saja.** Tidak ada grouped CV, search hyperparameter,
   test eksternal atau holdout final yang terlihat. Simpan split test sebelum
   melanjutkan eksperimen; jangan menggunakannya untuk tuning.
4. **State notebook bisa berubah antar-cell.** Kolom label dicampur ke DataFrame
   fitur lalu dibuang secara manual; bukan bug leakage pada fit yang dibaca,
   tetapi rawan salah pakai pada pengembangan. Package memisahkan X/y.
5. **Loader menyembunyikan kegagalan baca.** Distribusi berbasis `os.listdir`
   dapat berbeda dari jumlah citra yang benar-benar masuk model. Package gagal
   eksplisit pada supported image yang corrupt dan menyimpan manifest.
6. **Demo hanya contoh path Drive.** Tidak ada validasi input aplikasi,
   probabilitas terkalibrasi, atau penanganan input di luar domain.
7. **Lingkungan belum dikunci dan ada import tak terpakai.** Contoh:
   `train_test_split`, PIL/Image dan graphviz tidak diperlukan oleh baseline
   package yang sekarang. Ekstraksi yang identik tidak menjamin training identik
   jika urutan file/versi library berbeda.

## Perubahan yang sengaja dibuat di repo

- Path portable via YAML, package, CLI dan dependency declaration.
- Feature extractor bersama untuk train/evaluate/predict, default sama dengan
  cell 4; test kesetaraan numerik menggunakan citra sintetis.
- Sorting file deterministik, mapping label eksplisit, gagal cepat pada corrupt
  input; exact-byte duplicate guard di dalam split dan antar train/evaluasi.
- Artifact menyimpan feature config dan metadata, bukan classifier saja.
- Laporan JSON menambah balanced accuracy, specificity, ROC-AUC, manifest.
- Test dan CI; dataset dan artifact tidak di-commit.

**Belum dilakukan:** menjalankan 800/201 citra asli, memverifikasi sumber/lisensi,
audit pasien/near-duplicate, tuning, membangun web demo, atau deployment.
