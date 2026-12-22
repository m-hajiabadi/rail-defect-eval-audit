"""Model factory: torchvision classifiers, feature extractors, LR-Net (PyTorch
port of the original Keras model) and the prototypical embedding network."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tvm

# name -> (constructor, weights enum name, dotted path of the final Linear layer)
TV_MODELS = {
    "resnet18": ("resnet18", "ResNet18_Weights", "fc"),
    "resnet50": ("resnet50", "ResNet50_Weights", "fc"),
    "densenet121": ("densenet121", "DenseNet121_Weights", "classifier"),
    "vgg16": ("vgg16", "VGG16_Weights", "classifier.6"),
    "vgg19": ("vgg19", "VGG19_Weights", "classifier.6"),
    "efficientnet_b0": ("efficientnet_b0", "EfficientNet_B0_Weights", "classifier.1"),
    "efficientnet_b4": ("efficientnet_b4", "EfficientNet_B4_Weights", "classifier.1"),
    "convnext_tiny": ("convnext_tiny", "ConvNeXt_Tiny_Weights", "classifier.2"),
    "swin_t": ("swin_t", "Swin_T_Weights", "head"),
    "vit_b_16": ("vit_b_16", "ViT_B_16_Weights", "heads.head"),
    "mobilenet_v3_large": ("mobilenet_v3_large", "MobileNet_V3_Large_Weights", "classifier.3"),
}

PRETTY = {
    "resnet18": "ResNet-18", "resnet50": "ResNet-50", "densenet121": "DenseNet-121", "vgg16": "VGG-16",
    "vgg19": "VGG-19", "efficientnet_b0": "EfficientNet-B0", "efficientnet_b4": "EfficientNet-B4",
    "convnext_tiny": "ConvNeXt-T", "swin_t": "Swin-T", "vit_b_16": "ViT-B/16",
    "mobilenet_v3_large": "MobileNetV3-L", "lrnet": "LR-Net",
}


def _get_sub(model: nn.Module, path: str):
    parent = model
    parts = path.split(".")
    for p in parts[:-1]:
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    last = parts[-1]
    child = parent[int(last)] if last.isdigit() else getattr(parent, last)
    return parent, last, child


def _set_sub(model: nn.Module, path: str, new: nn.Module):
    parent, last, _ = _get_sub(model, path)
    if last.isdigit():
        parent[int(last)] = new
    else:
        setattr(parent, last, new)


def head_module(model: nn.Module, name: str) -> nn.Module:
    if name == "lrnet":
        return model.classifier[-1]
    return _get_sub(model, TV_MODELS[name][2])[2]


def _tv_build(name: str, pretrained: bool) -> nn.Module:
    ctor, wname, _ = TV_MODELS[name]
    weights = getattr(tvm, wname).IMAGENET1K_V1 if pretrained else None
    return getattr(tvm, ctor)(weights=weights)


def build_classifier(name: str, n_out: int, pretrained: bool = True) -> nn.Module:
    if name == "lrnet":
        return LRNet(n_out)
    m = _tv_build(name, pretrained)
    old = head_module(m, name)
    _set_sub(m, TV_MODELS[name][2], nn.Linear(old.in_features, n_out))
    return m


def build_feature_extractor(name: str, pretrained: bool = True):
    """Backbone that returns the pooled penultimate feature vector."""
    if name == "lrnet":
        m = LRNet(2)
        m.classifier[-1] = nn.Identity()
        return m, 64
    m = _tv_build(name, pretrained)
    old = head_module(m, name)
    dim = old.in_features
    _set_sub(m, TV_MODELS[name][2], nn.Identity())
    return m, dim


def cam_layer(model: nn.Module, name: str) -> nn.Module:
    """Last convolutional stage used for Grad-CAM."""
    if name.startswith("resnet"):
        return model.layer4
    if name.startswith("densenet"):
        return model.features.denseblock4  # (features output is modified by an in-place ReLU)
    if name.startswith(("convnext", "efficientnet", "mobilenet")):
        return model.features[-1]
    if name.startswith("vgg"):
        return model.features[-2]  # ReLU after the last conv layer (before MaxPool)
    if name == "lrnet":
        return model.blocks[-1]
    raise ValueError(f"Grad-CAM layer not defined for {name}")


# --------------------------------------------------------------------------- #
# LR-Net (Ganj et al., 2023) - PyTorch port of the Keras code used in the paper
# --------------------------------------------------------------------------- #
class _Conv(nn.Sequential):
    def __init__(self, cin, cout, k):
        super().__init__(nn.Conv2d(cin, cout, k, padding=k // 2), nn.ReLU(inplace=True))


class MKBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.c1_3, self.c1_5, self.c1_7 = _Conv(c, 48, 3), _Conv(c, 24, 5), _Conv(c, 12, 7)
        self.bn1_3, self.bn1_35, self.bn1_57 = nn.BatchNorm2d(48), nn.BatchNorm2d(c + 72), nn.BatchNorm2d(c + 84)
        self.c2_3, self.c2_52 = _Conv(48, 48, 3), _Conv(48, 24, 5)
        self.c2_5, self.c2_7 = _Conv(c + 72, 36, 5), _Conv(c + 84, 18, 7)
        self.bn3_57, self.bn3_3 = nn.BatchNorm2d(c + 54), nn.BatchNorm2d(c + 120)
        self.c4_3 = _Conv(c + 54, 72, 3)
        self.bn4_3 = nn.BatchNorm2d(72)
        cat = c + (c + 120) + 48 + (c + 72) + (c + 84) + (c + 54) + 72
        self.out = nn.Sequential(nn.Conv2d(cat, 24, 1), nn.ReLU(inplace=True), nn.BatchNorm2d(24), nn.MaxPool2d(2))

    def forward(self, x):
        o13, o15, o17 = self.c1_3(x), self.c1_5(x), self.c1_7(x)
        o135 = torch.cat([x, o13, o15], 1)
        o157 = torch.cat([x, o13, o15, o17], 1)
        b13, b135, b157 = self.bn1_3(o13), self.bn1_35(o135), self.bn1_57(o157)
        o23 = torch.cat([x, self.c2_3(b13), self.c2_52(b13), b13], 1)
        o357 = torch.cat([x, self.c2_5(b135), self.c2_7(b157)], 1)
        b357, b33 = self.bn3_57(o357), self.bn3_3(o23)
        b43 = self.bn4_3(self.c4_3(b357))
        return self.out(torch.cat([x, b33, b13, b135, b157, b357, b43], 1))


class LRNet(nn.Module):
    """Three MK blocks on a grayscale input + 4 dense layers (dropout 0.3)."""

    def __init__(self, n_out: int, img_size: int = 224):
        super().__init__()
        self.register_buffer("gray_w", torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1))
        self.blocks = nn.Sequential(MKBlock(1), MKBlock(24), MKBlock(24))
        s = img_size // 8
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(24 * s * s, 256), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(128, 128), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(64, n_out),
        )

    def forward(self, x):
        x = (x * self.gray_w).sum(1, keepdim=True)
        return self.classifier(self.blocks(x))


# --------------------------------------------------------------------------- #
# Prototypical network with optional supervised-contrastive projection
# --------------------------------------------------------------------------- #
class ProtoNet(nn.Module):
    def __init__(self, backbone="resnet50", emb_dim=128, hidden=512, pretrained=True,
                 metric="sqeuclidean", supcon_head=False):
        super().__init__()
        self.backbone_name = backbone
        self.backbone, feat_dim = build_feature_extractor(backbone, pretrained)
        self.feat_dim = feat_dim
        if emb_dim and emb_dim > 0:
            self.head = nn.Sequential(nn.Linear(feat_dim, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, emb_dim))
            self.out_dim = emb_dim
        else:
            self.head = nn.Identity()
            self.out_dim = feat_dim
        self.metric = metric
        if metric == "cosine":
            self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        else:
            self.log_scale = None
        self.proj = (nn.Sequential(nn.Linear(self.out_dim, self.out_dim), nn.ReLU(inplace=True),
                                   nn.Linear(self.out_dim, 128)) if supcon_head else None)

    def forward(self, x):
        return self.head(self.backbone(x))

    def logits(self, q: torch.Tensor, protos: torch.Tensor) -> torch.Tensor:
        # always fp32: squared distances must not be computed by fp16 autocast matmuls
        with torch.autocast(device_type=q.device.type, enabled=False):
            q, p = q.float(), protos.float()
            if self.metric == "cosine":
                return self.log_scale.float().exp() * (F.normalize(q, dim=1) @ F.normalize(p, dim=1).t())
            d2 = (q.pow(2).sum(1, keepdim=True) - 2.0 * (q @ p.t()) + p.pow(2).sum(1).unsqueeze(0)).clamp(min=0.0)
            if self.metric == "euclidean":
                return -(d2 + 1e-8).sqrt()
            return -d2

    def head_parameters(self):
        ps = list(self.head.parameters())
        if self.proj is not None:
            ps += list(self.proj.parameters())
        if self.log_scale is not None:
            ps.append(self.log_scale)
        return ps


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))
