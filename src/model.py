"""Pretrained backbones with a 2-class head."""
import torch.nn as nn
from torchvision import models


def build_model(arch: str = "resnet18", num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    if arch == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "densenet121":
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.densenet121(weights=weights)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    else:
        raise ValueError(f"unknown arch: {arch}")
    return model


def target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Last convolutional block, used as the Grad-CAM / Grad-CAM++ target layer."""
    if arch == "resnet18":
        return model.layer4[-1]
    if arch == "densenet121":
        return model.features.norm5
    raise ValueError(f"unknown arch: {arch}")
