"""Focal Loss — điểm nhấn của RetinaNet.

Giải quyết mất cân bằng foreground/background: giảm loss của các mẫu
"dễ" (đã phân loại đúng với confidence cao), tập trung vào mẫu khó.

    FL(p_t) = -α_t (1 − p_t)^γ log(p_t)
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


def sigmoid_focal_loss(
    logits: Tensor,
    targets: Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
    reduction: str = "mean",
) -> Tensor:
    """Focal loss dạng sigmoid (chuẩn torchvision).

    Args:
        logits: (N, C) — logits thô mỗi anchor/class
        targets: (N, C) — 1 nếu class đó xuất hiện tại anchor, 0 nếu không
    """
    p = torch.sigmoid(logits)
    ce_loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss


class FocalLoss(nn.Module):
    """Module Focal Loss tiện dùng."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean") -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        return sigmoid_focal_loss(logits, targets, self.alpha, self.gamma, self.reduction)
