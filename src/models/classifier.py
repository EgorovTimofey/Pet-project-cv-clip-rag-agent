"""
ResNet50 wrapper: build the model for our categories, load trained weights,
unfreeze layers, run inference on a single image.
"""

import torch
import torch.nn as nn
from torchvision import models

from src.config import CLASSIFIER_WEIGHTS_PATH
from src.data.dataset import get_transforms
from PIL import Image


def build_classifier(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.resnet50(weights=weights)

    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)

    return model


def freeze_backbone(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        if "fc" not in name:
            param.requires_grad = False


def unfreeze_last_block(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        if "fc" in name or "layer4" in name:
            param.requires_grad = True


def load_classifier(device: torch.device):
    checkpoint = torch.load(CLASSIFIER_WEIGHTS_PATH, map_location=device)

    num_classes = checkpoint["num_classes"]
    model = build_classifier(num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    label_encoder_classes = checkpoint["label_encoder_classes"]
    return model, label_encoder_classes


def predict_category(image_path, model, label_encoder_classes, device) -> str:
    transform = get_transforms(train=False)
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image_tensor)
        predicted_idx = output.argmax(dim=1).item()

    return label_encoder_classes[predicted_idx]
