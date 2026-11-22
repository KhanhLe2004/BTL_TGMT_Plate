"""Classification & Box regression subnets của RetinaNet (dùng chung mọi level)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class RetinaHead(nn.Module):
    """2 nhánh: cls (A×C kênh) và box (A×4 kênh), 4 lớp conv 3×3 + ReLU."""

    def __init__(
        self,
        in_channels: int = 256,
        num_anchors: int = 12,
        num_classes: int = 1,
        prior_prob: float = 0.01,
    ) -> None:
        super().__init__()
        self.num_anchors = num_anchors
        self.num_classes = num_classes

        def _stack_convs() -> list[nn.Module]:
            layers = []
            for _ in range(4):
                layers.append(nn.Conv2d(in_channels, in_channels, 3, padding=1))
                layers.append(nn.ReLU(inplace=True))
            return layers

        self.cls_tower = nn.Sequential(*_stack_convs())
        self.box_tower = nn.Sequential(*_stack_convs())

        self.cls_head = nn.Conv2d(in_channels, num_anchors * num_classes, 3, padding=1)
        self.box_head = nn.Conv2d(in_channels, num_anchors * 4, 3, padding=1)

        self._init_weights(prior_prob)

    def _init_weights(self, prior_prob: float) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Bias cls cuối: pi = prior_prob → ít FP giai đoạn đầu (mẹo chuẩn RetinaNet)
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_head.bias, bias_value)

    def forward(self, features: list[torch.Tensor]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        cls_logits, box_preds = [], []
        for feat in features:
            cls_logits.append(self.cls_head(self.cls_tower(feat)))
            box_preds.append(self.box_head(self.box_tower(feat)))
        return cls_logits, box_preds
