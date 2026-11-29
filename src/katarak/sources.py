"""Menebak sumber dataset & ID pasien dari nama file.

Dataset skripsi diambil dari AMDNet23 (Mendeley Data, doi:10.17632/yj35kjgrv3.1), yang
merupakan kompilasi beberapa dataset publik. Pola nama file berikut ditemukan lewat
`katarak audit` dan dicocokkan dengan Tabel 1 paper AMDNet23 (lihat data/README.md):

| Pola                      | Sumber asli (dugaan)                      | Kelas yang ada    |
|---------------------------|-------------------------------------------|-------------------|
| `10007_left.jpeg`         | DR-200 / Kaggle DR 2015 (EyePACS)         | normal saja       |
| `2203_right.jpg`          | ODIR-5K                                   | normal + katarak  |
| `_90_4479779.jpg`         | Eye_Diseases_Classification (Kaggle)      | katarak saja      |
| `img_0501.jpg`            | Fundus Dataset                            | katarak saja      |
| `cataract_083.jpg`        | Fundus Dataset (resolusi sama dgn img_)   | katarak saja      |

`Copy of X.jpg` dan `X (1).jpg` adalah salinan manual dari `X.jpg`.
"""

from __future__ import annotations

import re
from pathlib import PurePath

SOURCE_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("eyepacs", re.compile(r"^(\d+)_(left|right)\.jpeg$", re.I)),
    ("odir", re.compile(r"^(\d+)_(left|right)\.jpg$", re.I)),
    ("lowres_cataract", re.compile(r"^_\d+_\d+\.jpg$", re.I)),
    ("img_series", re.compile(r"^img_\d+\.jpg$", re.I)),
    ("cataract_series", re.compile(r"^cataract_\d+\.jpg$", re.I)),
]

_COPY_PREFIX = re.compile(r"^copy of ", re.I)
_COPY_SUFFIX = re.compile(r" \(\d+\)(?=\.[^.]+$)")


def canonical_name(path: str) -> str:
    """Nama file tanpa penanda salinan: 'Copy of a (1).jpg' -> 'a.jpg'."""
    name = PurePath(path.replace("\\", "/")).name
    return _COPY_SUFFIX.sub("", _COPY_PREFIX.sub("", name))


def is_copy(path: str) -> bool:
    return canonical_name(path) != PurePath(path.replace("\\", "/")).name


def infer_source(path: str) -> str:
    name = canonical_name(path)
    for source, pattern in SOURCE_PATTERNS:
        if pattern.match(name):
            return source
    return "other"


def patient_group(path: str) -> str:
    """ID grup untuk split/CV: mata kiri & kanan pasien yang sama -> grup yang sama.

    Untuk sumber tanpa ID pasien, tiap gambar (setelah dinormalisasi dari salinan) jadi grupnya
    sendiri, sehingga salinan selalu berada di fold yang sama dengan aslinya.
    """
    name = canonical_name(path)
    source = infer_source(path)
    for src, pattern in SOURCE_PATTERNS:
        if src == source:
            m = pattern.match(name)
            if m and m.groups():
                return f"{source}:{m.group(1)}"
    return f"{source}:{name.lower()}"
