"""YOLOv8n — baseline: wrapper model (engine Ultralytics, hyperparams mặc định)."""
from __future__ import annotations

from src.detection._yolo_common import YoloDetectorBase

DEFAULT_WEIGHTS = "checkpoints/detection/yolov8n_best.pt"


class YOLOv8nDetector(YoloDetectorBase):
    """Baseline detector YOLOv8n.

    Usage:
        det = YOLOv8nDetector(DEFAULT_WEIGHTS)
        boxes = det.detect(image_bgr)
    """

    name = "yolov8n"

    def __init__(self, weights_path: str = DEFAULT_WEIGHTS, device: str = "0") -> None:
        super().__init__(weights_path, device)
