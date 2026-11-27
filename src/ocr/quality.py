"""Quality gate cho crop OCR: phát hiện biển bị cắt/không đủ để bỏ OCR.

Model nhỏ MobileNetV3-Small, train từ skipped/partial_corner + review_rejected
(positive) và crop bình thường (negative). Checkpoint:
checkpoints/ocr/crop_quality.pth
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import cv2
import numpy as np
import torch

from src.utils.common import PROJECT_ROOT
from src.utils.logger import get_logger

log = get_logger(__name__)

CHECKPOINT = PROJECT_ROOT / "checkpoints" / "ocr" / "crop_quality.pth"
_LOCK = threading.Lock()
_MODEL = None
# Checkpoint được train ở threshold 0.85; demo ưu tiên precision nên mặc định 0.9
# (vẫn bắt được biển bị cắt rõ như 31L-181.42, hạn chế bỏ OCR nhầm crop bình thường).
_THRESHOLD = 0.9
_IMG = 128


class _QualityGate:
    def __init__(self, checkpoint: Path) -> None:
        from torchvision.models import mobilenet_v3_small

        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.threshold = float(os.getenv("OCR_QUALITY_THRESHOLD", "0.9"))
        self.img_size = int(ck.get("img_size", 128))
        model = mobilenet_v3_small(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = torch.nn.Linear(in_features, 1)
        model.load_state_dict(ck["model"])
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model.eval().to(self.device)
        self.model = model
        log.info("[quality] Đã nạp %s | threshold=%.2f", checkpoint, self.threshold)

    @torch.inference_mode()
    def probability(self, image: np.ndarray) -> float:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)
        x = (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / \
            torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        x = x.unsqueeze(0).to(self.device)
        return float(torch.sigmoid(self.model(x)).item())


def is_bad_crop(image: np.ndarray) -> bool:
    """True nếu crop giống skipped/partial, nên bỏ OCR."""
    if os.getenv("OCR_QUALITY_GATE", "1") == "0":
        return False
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return False
    # Ảnh quá nhỏ/đồng nhất: không đủ căn cứ, để OCR xử lý.
    if min(image.shape[:2]) < 12:
        return True
    if float(image.std()) < 3.0:
        return False
    if not CHECKPOINT.exists():
        return False
    global _MODEL, _THRESHOLD
    try:
        if _MODEL is None:
            with _LOCK:
                if _MODEL is None:
                    _MODEL = _QualityGate(CHECKPOINT)
                    _THRESHOLD = _MODEL.threshold
        thr = float(os.getenv("OCR_QUALITY_THRESHOLD", str(_THRESHOLD)))
        return _MODEL.probability(image) >= thr
    except Exception as e:
        log.warning("quality gate lỗi: %s", e)
        return False
