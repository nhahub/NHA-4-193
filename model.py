"""
src/model.py
Model architecture: MobileNetV2 backbone + ArcFace cosine classifier.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

from config.config import EMBEDDING_DIM, ARCFACE_MARGIN, ARCFACE_SCALE


class ArcFaceClassifier(nn.Module):
    """
    Cosine classifier with optional additive angular margin (ArcFace-style).

    - Training   : applies margin to push intra-class embeddings tighter.
    - Inference  : standard cosine similarity (margin term is zero).
    """

    def __init__(
        self,
        embedding_dim: int = EMBEDDING_DIM,
        num_classes: int   = 1,
        margin: float      = ARCFACE_MARGIN,
        scale: float       = ARCFACE_SCALE,
    ):
        super().__init__()
        self.margin = margin
        self.scale  = scale
        self.weight = nn.Parameter(torch.Tensor(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor = None):
        w_norm = F.normalize(self.weight, p=2, dim=1)
        cosine = F.linear(embeddings, w_norm)           # (B, C)

        if labels is None or not self.training:
            return cosine * self.scale

        # Apply margin to the target class only
        theta   = torch.acos(cosine.clamp(-1 + 1e-7, 1 - 1e-7))
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
        cosine_with_margin = torch.cos(theta + self.margin * one_hot)
        return cosine_with_margin * self.scale


class FaceRecognitionModelV2(nn.Module):
    """
    MobileNetV2 backbone + larger embedding head + ArcFace classifier.

    Architecture
    ------------
    MobileNetV2.features
        → AdaptiveAvgPool2d  → (B, 1280)
        → FC(1280, 512) + BN + PReLU + Dropout(0.4)
        → L2-normalized 512-dim embedding
        → ArcFace cosine classifier
    """

    def __init__(self, num_classes: int, embedding_dim: int = EMBEDDING_DIM):
        super().__init__()
        backbone      = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        self.backbone = backbone.features
        self.pool     = nn.AdaptiveAvgPool2d(1)

        self.embedding_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1280, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.PReLU(),           # Parametric ReLU — learns negative slope
            nn.Dropout(0.4),
        )
        self.classifier = ArcFaceClassifier(embedding_dim, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        labels: torch.Tensor = None,
        return_embedding: bool = False,
    ):
        feat       = self.pool(self.backbone(x))           # (B, 1280, 1, 1)
        embeddings = self.embedding_head(feat)             # (B, embedding_dim)
        embeddings = F.normalize(embeddings, p=2, dim=1)  # L2-normalise

        if return_embedding:
            return embeddings

        logits = self.classifier(embeddings, labels)
        return logits, embeddings


def build_model(num_classes: int, device: torch.device) -> FaceRecognitionModelV2:
    """Convenience factory: build and move model to device."""
    model = FaceRecognitionModelV2(num_classes=num_classes, embedding_dim=EMBEDDING_DIM)
    return model.to(device)


def freeze_backbone(model: FaceRecognitionModelV2) -> None:
    for param in model.backbone.parameters():
        param.requires_grad = False
    print("🔒 Backbone frozen — training head + classifier only")


def unfreeze_backbone(model: FaceRecognitionModelV2) -> None:
    for param in model.backbone.parameters():
        param.requires_grad = True
    print("🔓 Backbone unfrozen — full model fine-tuning")
