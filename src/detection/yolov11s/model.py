"""YOLOv11s — fine-tune 1: kiến trúc mới hơn, tuning hyperparams + augmentation mạnh."""
from __future__ import annotations

from src.detection._yolo_common import YoloDetectorBase

DEFAULT_WEIGHTS = "checkpoints/detection/yolov11s_best.pt"


class YOLOv11sDetector(YoloDetectorBase):
    """Fine-tune detector YOLOv11s."""

    name = "yolov11s"

    def __init__(self, weights_path: str = DEFAULT_WEIGHTS, device: str = "0") -> None:
        super().__init__(weights_path, device)
