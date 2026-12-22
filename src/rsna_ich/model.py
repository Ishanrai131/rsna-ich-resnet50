"""Model definition: ImageNet-pretrained ResNet-50 with six sigmoid outputs."""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision
from torchvision.models import ResNet50_Weights

from .labels import NUM_LABELS


def build_model(
    arch: str = "resnet50",
    num_classes: int = NUM_LABELS,
    pretrained: bool = True,
    dropout: float = 0.0,
) -> nn.Module:
    """Build a 2D ResNet-50 for multi-label classification.

    The ImageNet classifier is replaced by one linear layer with ``num_classes``
    outputs.  Outputs are raw logits; apply ``torch.sigmoid`` to get the
    probability of each hemorrhage type (they are independent, not exclusive).
    """
    if arch != "resnet50":
        raise ValueError(f"unsupported architecture {arch!r}; only 'resnet50' is available")
    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = torchvision.models.resnet50(weights=weights)
    in_features = model.fc.in_features
    if dropout and dropout > 0:
        model.fc = nn.Sequential(nn.Dropout(float(dropout)), nn.Linear(in_features, num_classes))
    else:
        model.fc = nn.Linear(in_features, num_classes)
    return model
