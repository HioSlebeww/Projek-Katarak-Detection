"""Konfigurasi eksperimen berbasis YAML."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    root: str = "data/raw"
    train_dir: str = "train"
    valid_dir: str = "valid"
    test_dir: str | None = None
    classes: list[str] = field(default_factory=lambda: ["normal", "cataract"])
    # Jika diisi, split dibaca dari manifest CSV (lihat `katarak make-splits`), bukan dari folder.
    manifest: str | None = None


@dataclass
class PreprocessingConfig:
    image_size: int = 128
    crop_fundus: bool = False
    clahe: bool = False
    # Harmonisasi lintas sumber: samakan resolusi efektif & kompresi semua gambar.
    harmonize_size: int | None = None   # resize (INTER_AREA) ke NxN sebelum diproses
    jpeg_quality: int | None = None     # re-encode JPEG dengan kualitas ini (mis. 75)
    harmonize_blur: float | None = None  # Gaussian sigma sebelum re-encode (hapus artefak blok)
    # Masker lingkaran: hitamkan di luar radius (rasio × setengah sisi terpanjang) setelah crop.
    # Menghapus artefak tepi/masker kamera (mis. "notch") yang bisa menjadi shortcut sumber.
    circle_mask: float | None = None


@dataclass
class FeatureConfig:
    distances: list[int] = field(default_factory=lambda: [1])
    angles: list[float] = field(default_factory=lambda: [0])
    levels: int = 256
    properties: list[str] = field(
        default_factory=lambda: ["contrast", "correlation", "energy", "homogeneity"]
    )
    aggregate: str = "none"


@dataclass
class ModelConfig:
    name: str = "random_forest"
    scale: bool = False
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationConfig:
    cv_folds: int = 5
    group_by_patient: bool = True  # mata kiri/kanan pasien yang sama & salinan file di fold sama
    report_test: bool = False  # test set dikunci; aktifkan hanya untuk evaluasi akhir


@dataclass
class DeepConfig:
    """Fase 3: CNN transfer learning (torchvision). Dipakai oleh `katarak cnn-*`."""
    arch: str = "efficientnet_b0"   # nama model torchvision: efficientnet_b0, resnet50, ...
    pretrained: bool = True         # bobot ImageNet
    epochs: int = 25
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    freeze_epochs: int = 1          # epoch awal: hanya head yang dilatih
    patience: int = 6               # early stopping (ROC-AUC di subset early-stop)
    early_stop_frac: float = 0.15   # porsi TRAIN (per pasien) utk early stopping; valid bersih
    augment: bool = True
    dropout: float = 0.2
    num_workers: int = 2
    amp: bool = True                # mixed precision (hanya jika CUDA)


@dataclass
class Config:
    experiment_name: str = "experiment"
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    deep: DeepConfig = field(default_factory=DeepConfig)
    output_dir: str = "artifacts"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Config:
        sections = {
            "data": DataConfig,
            "preprocessing": PreprocessingConfig,
            "features": FeatureConfig,
            "model": ModelConfig,
            "evaluation": EvaluationConfig,
            "deep": DeepConfig,
        }
        known = set(cls.__dataclass_fields__)
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Key config tidak dikenal: {sorted(unknown)}")
        kwargs: dict[str, Any] = {}
        for key, value in raw.items():
            if key in sections:
                kwargs[key] = sections[key](**(value or {}))
            else:
                kwargs[key] = value
        return cls(**kwargs)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(yaml.safe_load(f) or {})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_yaml(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False, allow_unicode=True)
