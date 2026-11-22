"""Interface chung cho các detector biển số."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class Box:
    """Bounding box với toạ độ pixel (x1, y1, x2, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 1.0
    cls_id: int = 0

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    def scale(self, sx: float, sy: float) -> "Box":
        """Nhân toạ độ với hệ số (vd: chuyển box từ ảnh letterbox về ảnh gốc)."""
        return Box(self.x1 * sx, self.y1 * sy, self.x2 * sx, self.y2 * sy, self.confidence, self.cls_id)

    def translate(self, dx: float, dy: float) -> "Box":
        return Box(self.x1 + dx, self.y1 + dy, self.x2 + dx, self.y2 + dy, self.confidence, self.cls_id)

    def clip(self, w: int, h: int) -> "Box":
        return Box(
            max(0, min(self.x1, w)),
            max(0, min(self.y1, h)),
            max(0, min(self.x2, w)),
            max(0, min(self.y2, h)),
            self.confidence,
            self.cls_id,
        )


class BaseDetector(ABC):
    """Interface chung cho YOLOv8n / YOLOv11s / RetinaNet.

    Usage:
        det = YOLOv8Detector("checkpoints/detection/yolov8n_best.pt")
        boxes = det.detect(image_bgr)   # List[Box] toạ độ pixel trên ảnh gốc
    """

    name: str = "base"

    def __init__(self, weights_path: str, device: str = "0") -> None:
        self.weights_path = weights_path
        self.device = device

    @abstractmethod
    def load(self) -> None:
        """Nạp weights vào bộ nhớ."""

    @abstractmethod
    def detect(self, image: np.ndarray, conf_thresh: float = 0.25) -> list[Box]:
        """Phát hiện biển số trên ảnh BGR.

        Returns:
            Danh sách Box theo toạ độ pixel của ảnh ĐẦU VÀO (không letterbox).
        """
        raise NotImplementedError

    @abstractmethod
    def unload(self) -> None:
        """Giải phóng model khỏi bộ nhớ (dùng cho ModelManager trên web)."""
