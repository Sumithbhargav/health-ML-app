"""Model architectures copied from `Lung_Cancer_Detection_final.ipynb`.

The class names, layer names and constructor arguments are kept IDENTICAL to the notebook so
that the `state_dict` files it saved (`outputs/*.pth`) load without any key renaming.

Only change: `build_backbone(..., pretrained=False)` builds the torchvision backbone WITHOUT
downloading ImageNet weights. The notebook needed ImageNet weights as a starting point for
training; at inference time every backbone weight is overwritten by the saved `.pth` file
anyway, so downloading them would only waste time and require internet access.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


# --------------------------------------------------------------------------- Model 1
class CustomCNN(nn.Module):
    def __init__(self, base_filters=32, n_blocks=4, dropout=0.5, fc_units=256, num_classes=2):
        super().__init__()
        layers, c_in = [], 3
        for i in range(n_blocks):
            c_out = base_filters * 2 ** i
            layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                       nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2), nn.Dropout2d(0.1)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(c_in, fc_units), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout), nn.Linear(fc_units, num_classes))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


# --------------------------------------------------------------------------- shared backbone
def build_backbone(name, pretrained: bool = False):
    """Returns (feature extractor that outputs a [B, C] vector, C, list of 'last block' modules)."""
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        dim = m.fc.in_features; m.fc = nn.Identity(); last = [m.layer4]
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        dim = m.classifier[1].in_features; m.classifier = nn.Identity(); last = [m.features[-3:]]
    elif name == "densenet121":
        m = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        dim = m.classifier.in_features; m.classifier = nn.Identity(); last = [m.features.denseblock4, m.features.norm5]
    else:
        raise ValueError(name)
    return m, dim, last


def set_trainable(backbone, last_blocks, mode):
    # Kept for parity with the notebook; has no effect on inference.
    for p in backbone.parameters():
        p.requires_grad = (mode == "all")
    if mode == "last_block":
        for blk in last_blocks:
            for p in blk.parameters():
                p.requires_grad = True


# --------------------------------------------------------------------------- Model 2
class PretrainedClassifier(nn.Module):
    def __init__(self, backbone="resnet50", dropout=0.4, trainable="last_block", num_classes=2, pretrained=False):
        super().__init__()
        self.backbone, dim, last = build_backbone(backbone, pretrained)
        set_trainable(self.backbone, last, trainable)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, num_classes))

    def forward(self, x):
        return self.head(self.backbone(x))


# --------------------------------------------------------------------------- Model 3
class CustomBranch(nn.Module):
    def __init__(self, f=16):
        super().__init__()

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                                 nn.ReLU(inplace=True), nn.MaxPool2d(2))

        self.net = nn.Sequential(blk(3, f), blk(f, 2 * f), blk(2 * f, 4 * f), blk(4 * f, 8 * f),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.out_dim = 8 * f

    def forward(self, x):
        return self.net(x)


class HybridModel(nn.Module):
    def __init__(self, backbone="efficientnet_b0", trainable="last_block", custom_filters=16,
                 hidden=256, dropout=0.4, num_classes=2, pretrained=False):
        super().__init__()
        self.backbone, dim, last = build_backbone(backbone, pretrained)
        set_trainable(self.backbone, last, trainable)
        self.custom_branch = CustomBranch(custom_filters)
        fused = dim + self.custom_branch.out_dim
        self.attention = nn.Sequential(nn.Linear(fused, fused // 8), nn.ReLU(inplace=True),
                                       nn.Linear(fused // 8, fused), nn.Sigmoid())
        self.head = nn.Sequential(nn.BatchNorm1d(fused), nn.Dropout(dropout), nn.Linear(fused, hidden),
                                  nn.ReLU(inplace=True), nn.Dropout(dropout / 2), nn.Linear(hidden, num_classes))

    def forward(self, x):
        z = torch.cat([self.backbone(x), self.custom_branch(x)], dim=1)
        z = z * self.attention(z)
        return self.head(z)
