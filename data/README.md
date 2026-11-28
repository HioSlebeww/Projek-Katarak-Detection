# Dataset

Folder ini **tidak di-commit** ke Git (kecuali file ini). Letakkan dataset dengan struktur berikut,
sama seperti di Google Drive pada notebook skripsi:

```
data/raw/
├── train/
│   ├── normal/
│   └── cataract/
└── valid/
    ├── normal/
    └── cataract/
```

Opsional: tambahkan `data/raw/test/{normal,cataract}` lalu isi `data.test_dir: test` di config.

## Split v2 (`data/splits/v2.csv`)

Manifest dataset bersih yang **di-commit** agar split bisa direproduksi persis. Berisi path relatif
terhadap `data.root` (folder gambar di atas tetap tidak di-commit). Isinya: 978 gambar (23 salinan
dibuang), split per pasien train/valid/test = 698/140/140, distratifikasi kelas × sumber.
Dibuat dengan:

```bash
katarak make-splits -c configs/baseline_glcm_rf.yaml -o data/splits/v2.csv
# atau tanpa membaca gambar, dari hasil audit:
katarak make-splits -c configs/baseline_glcm_rf.yaml -o data/splits/v2.csv \
    --from-metadata artifacts/audit/image_metadata.csv
```

Komposisi yang dipakai pada skripsi:

| Split | Normal | Cataract | Total |
|---|---|---|---|
| train | 400 | 400 | 800 |
| valid | 101 | 100 | 201 |

## Sumber: AMDNet23 (Mendeley Data)

- **Dataset:** *AMDNet23: Fundus Image Dataset for Age-Related Macular Degeneration Disease Detection*
- **Link / DOI:** https://data.mendeley.com/datasets/yj35kjgrv3/1 · `10.17632/yj35kjgrv3.1`
- **Paper:** Ali dkk., *AMDNet23* — [arXiv:2308.15822](https://arxiv.org/abs/2308.15822),
  *Intelligent Systems with Applications* (2024)
- **Lisensi:** belum terverifikasi. Karena itu gambar **tidak** di-commit ke repo ini (termasuk
  output gambar di notebook skripsi). Yang disimpan hanya path relatif, hash, dan fitur/metrik
  agregat. Cek lisensi di halaman Mendeley sebelum mendistribusikan gambar, dan cantumkan sitasi
  di atas.
- AMDNet23 sendiri adalah **kompilasi** dari beberapa dataset publik, dengan 4 kelas:
  Normal, Diabetes, AMD, dan Cataract. Proyek ini memakai kelas **Normal** dan **Cataract**
  (keduanya dari AMDNet23, dikonfirmasi pemilik proyek).

### Komposisi per sumber asli

Tabel 1 paper AMDNet23 dibandingkan dengan hasil `katarak audit` pada data proyek ini
(pengelompokan berdasarkan pola nama file dan resolusi; setelah 23 salinan dibuang):

| Sumber asli (paper) | Normal (paper) | Katarak (paper) | Pola nama file di data ini | Normal | Katarak | Resolusi median |
|---|---|---|---|---|---|---|
| ODIR | 168 | 256 | `2203_right.jpg` | 161 | 229 | ~1400 px |
| DR-200 (Kaggle DR 2015 / EyePACS) | 332 | – | `10007_left.jpeg` | 337 | 0 | 2672 px |
| Fundus Dataset | – | 44 | `img_0501.jpg`, `cataract_083.jpg`* | 0 | 80 | 1486 px |
| Eye_Diseases_Classification (Kaggle) | – | 200 | `_90_4479779.jpg` | 0 | 169 | **228 px** |
| lain-lain | | | | 2 | 0 | |

\* Pemetaan per pola nama file adalah **dugaan** (berdasarkan nama, resolusi, dan jumlah).
`img_` dan `cataract_` memakai resolusi kamera yang sama (1486 px).

**Konsekuensi:** cara AMDNet23 disusun membuat kelas hampir identik dengan sumber gambar. Dua
pertiga gambar normal berasal dari DR-200, yang tidak menyumbang katarak sama sekali. Sekitar
setengah gambar katarak berasal dari sumber yang tidak menyumbang gambar normal. Lihat
[`docs/FINDINGS.md`](../docs/FINDINGS.md).

Data proyek ini juga berisi 23 salinan file manual (`Copy of …`, `… (1)`).
