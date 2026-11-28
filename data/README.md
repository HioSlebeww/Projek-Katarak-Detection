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

Komposisi yang dipakai pada skripsi:

| Split | Normal | Cataract | Total |
|---|---|---|---|
| train | 400 | 400 | 800 |
| valid | 101 | 100 | 201 |

## Dugaan sumber (dari pola nama file, lihat `docs/FINDINGS.md`)

| Pola nama file | Dugaan sumber | Normal | Katarak |
|---|---|---|---|
| `10007_left.jpeg` | EyePACS (Kaggle Diabetic Retinopathy Detection) | 337 | 0 |
| `2203_right.jpg` | ODIR-5K | 162 | 240 |
| `_90_4479779.jpg` | dataset katarak resolusi rendah (228 px) | 0 | 171 |
| `img_0501.jpg`, `cataract_083.jpg` | dataset katarak lain | 0 | 89 |

Termasuk 23 file salinan manual (`Copy of …`, `… (1)`).

> TODO: konfirmasi link & lisensi tiap sumber di sini. Ini penting untuk reproducibility
> dan untuk menjelaskan bias sumber data.
