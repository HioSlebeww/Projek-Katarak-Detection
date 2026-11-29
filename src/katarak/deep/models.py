"""Backbone torchvision + head biner, dengan akses ke embedding & layer target Grad-CAM."""

from __future__ import annotations

import torch
from torch import nn


class CataractCNN(nn.Module):
    def __init__(self, backbone: nn.Module, in_features: int, cam_layer: nn.Module,
                 dropout: float = 0.2):
        super().__init__()
        self.backbone = backbone          # output: embedding (B, in_features)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, 1))
        self.cam_layer = cam_layer        # feature map terakhir untuk Grad-CAM

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # logit katarak (B,)
        return self.head(self.backbone(x)).squeeze(1)


def build_cnn(arch: str, pretrained: bool = True, dropout: float = 0.2) -> CataractCNN:
    from torchvision import models

    weights = "DEFAULT" if pretrained else None
    m = models.get_model(arch, weights=weights)
    if hasattr(m, "fc") and isinstance(m.fc, nn.Linear):            # ResNet / RegNet
        in_f, m.fc = m.fc.in_features, nn.Identity()
        cam = m.layer4 if hasattr(m, "layer4") else m.trunk_output
    elif hasattr(m, "classifier"):  # EfficientNet / MobileNet / ConvNeXt
        last = [i for i, layer in enumerate(m.classifier) if isinstance(layer, nn.Linear)][-1]
        if last == 0:
            in_f = m.classifier[0].in_features
            m.classifier = nn.Identity()
        else:  # pertahankan layer sebelum Linear terakhir (mis. LayerNorm+Flatten ConvNeXt)
            in_f = m.classifier[last].in_features
            m.classifier = nn.Sequential(*[layer for layer in list(m.classifier)[:last]
                                           if not isinstance(layer, nn.Dropout)])
        cam = m.features[-1]
    else:
        raise ValueError(f"Arsitektur '{arch}' belum didukung")
    return CataractCNN(m, in_f, cam, dropout)


def head_parameters(model: CataractCNN):
    return model.head.parameters()
