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

> TODO: catat sumber dataset, link, dan lisensinya di sini (mis. Kaggle / ODIR).
> Ini penting untuk reproducibility dan untuk analisis bias sumber data
> (lihat `katarak audit`).
