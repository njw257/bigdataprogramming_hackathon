"""Self-contained evaluator for one 12-class transfer learning model."""

import torch
from torch import nn
from torchvision import models, transforms


MODEL_KIND = "dinov2_small"
CLASSES = [
    "battery", "biological", "brown-glass", "cardboard", "clothes", "green-glass",
    "metal", "paper", "plastic", "shoes", "trash", "white-glass",
]
IMAGE_SIZE = 224
TRANSFORMERS = {
    "dinov2_small": "vit_small_patch14_dinov2.lvd142m",
    "siglip2_base": "vit_base_patch16_siglip_224.v2_webli",
}
CONVNETS = {
    "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.DEFAULT),
    "efficientnet_v2_s": (models.efficientnet_v2_s, models.EfficientNet_V2_S_Weights.DEFAULT),
    "mobilenet_v3_large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.DEFAULT),
}


def build_model(pretrained=False):
    if MODEL_KIND in TRANSFORMERS:
        import timm

        registered = TRANSFORMERS[MODEL_KIND]
        architecture = registered if pretrained else registered.split(".", 1)[0]
        return timm.create_model(architecture, pretrained=pretrained, img_size=IMAGE_SIZE,
                                 num_classes=len(CLASSES))
    factory, weights = CONVNETS[MODEL_KIND]
    model = factory(weights=weights if pretrained else None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))
    return model


def classification_head(model):
    return model.get_classifier() if MODEL_KIND in TRANSFORMERS else model.classifier[-1]


def get_transform():
    siglip = MODEL_KIND == "siglip2_base"
    mean = (0.5, 0.5, 0.5) if siglip else (0.485, 0.456, 0.406)
    std = (0.5, 0.5, 0.5) if siglip else (0.229, 0.224, 0.225)
    interpolation = (transforms.InterpolationMode.BICUBIC if MODEL_KIND in TRANSFORMERS
                     else transforms.InterpolationMode.BILINEAR)
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=interpolation, antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def load_model(weights_path, device):
    model = build_model(pretrained=False).float()
    saved = torch.load(weights_path, map_location="cpu", weights_only=True)
    if saved.get("format") == "rowwise_int8_v1":
        state = saved["state_dict"]
        for key, scales in saved["scales"].items():
            quantized = state[key]
            scale_shape = (-1,) + (1,) * (quantized.ndim - 1)
            state[key] = quantized.float() * scales.reshape(scale_shape)
    else:
        state = saved
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
