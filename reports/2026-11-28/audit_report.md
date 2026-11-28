# Laporan Audit Dataset

- Total gambar: **1001**  (tidak terbaca: 0)
- Grup duplikat persis (MD5): **23**
- Duplikat persis lintas split (leakage): **0**
- Near-duplicate lintas split (dHash ≤ 4): **2046**

## Statistik per split & kelas

|                       |   n |   width_median |   height_median |   width_min |   width_max |   file_kb_median |   black_border_median |
|:----------------------|----:|---------------:|----------------:|------------:|------------:|-----------------:|----------------------:|
| ('train', 'cataract') | 400 |           1398 |          1398   |         161 |        2938 |          119.278 |                 0.198 |
| ('train', 'normal')   | 400 |           2220 |          2030.5 |         271 |        3225 |          448.922 |                 0.209 |
| ('valid', 'cataract') | 100 |           1398 |          1398   |         209 |        2489 |          123.506 |                 0.206 |
| ('valid', 'normal')   | 101 |           2221 |          2053   |         268 |        2975 |          524.466 |                 0.209 |

## Format file per kelas

| class_name   |   .jpeg |   .jpg |
|:-------------|--------:|-------:|
| cataract     |       0 |    500 |
| normal       |     337 |    164 |

## Uji shortcut: menebak kelas hanya dari metadata file

Akurasi CV 5-fold: **93.71% ± 1.33%**

⚠️ TINGGI — kelas sangat mudah ditebak dari metadata. Kemungkinan besar kelas berasal dari sumber berbeda; hasil model gambar perlu dicurigai dan diverifikasi (mis. Grad-CAM, normalisasi resolusi, data eksternal).

Feature importance metadata:

- `file_size_kb`: 0.2969
- `height`: 0.1996
- `width`: 0.1932
- `bytes_per_pixel`: 0.1669
- `black_border_ratio`: 0.092
- `aspect_ratio`: 0.0514
- `is_png`: 0.0
