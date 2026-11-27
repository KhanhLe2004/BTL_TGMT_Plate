"""Interface chung cho các mô hình OCR biển số."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class OcrResult:
    """Kết quả nhận diện 1 ảnh biển số (crop)."""

    text: str                          # chuỗi kí tự thô model đọc được
    confidence: float = 1.0            # confidence trung bình
    char_confidences: list[float] = field(default_factory=list)  # confidence từng kí tự
    time_ms: float = 0.0               # thời gian nhận diện (ms)
    orientation_deg: int = 0           # hướng đã chọn khi orientation TTA
    deskew_angle: float = 0.0          # góc deskew đã áp dụng
    plate_shape: str | None = None      # shape của biến thể được chọn

    def __repr__(self) -> str:
        return f"OcrResult(text='{self.text}', conf={self.confidence:.3f})"


class BaseOCR(ABC):
    """Interface chung cho CRNN / VietOCR / PARSeq.

    Usage:
        ocr = CRNNModel("checkpoints/ocr/crnn_baseline_best.pth", "configs/ocr/crnn_baseline.yaml")
        result = ocr.recognize(crop_bgr)   # OcrResult
    """

    name: str = "base"

    def __init__(self, weights_path: str | None = None, config_path: str | None = None, device: str = "cuda") -> None:
        self.weights_path = weights_path
        self.config_path = config_path
        self.device = device

    @abstractmethod
    def load(self) -> None:
        """Nạp model vào bộ nhớ."""

    @abstractmethod
    def recognize(self, image: np.ndarray, plate_shape: str | None = None) -> OcrResult:
        """Đọc kí tự từ ảnh biển số (BGR crop).

        Args:
            plate_shape: "wide" | "car2row" | "square" | "tall" | None
                (dùng để quyết định có tách 2 dòng hay không).
        """
        raise NotImplementedError

    def recognize_oriented(
        self,
        image: np.ndarray,
        plate_shape: str | None = None,
        use_deskew: bool = True,
        use_tta: bool = True,
        max_angle: float = 20.0,
    ) -> OcrResult:
        """Nhận diện có deskew + orientation TTA (mặc định 4 hướng)."""
        from src.ocr.orientation import recognize_oriented

        return recognize_oriented(
            self, image, plate_shape=plate_shape,
            use_deskew=use_deskew, use_tta=use_tta, max_angle=max_angle,
        )

    @abstractmethod
    def unload(self) -> None:
        """Giải phóng model khỏi bộ nhớ."""
