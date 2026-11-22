"""Early stopping cho YOLOv11s: theo dõi mAP@0.5 trên val, patience=10."""
from __future__ import annotations

from src.detection._yolo_common import BestMapTracker


class YOLOv11sEarlyStopping(BestMapTracker):
    """Early stopping: dừng khi mAP@0.5 không cải thiện 10 epoch liên tiếp."""

    def __init__(self, patience: int = 10) -> None:
        super().__init__(patience=patience)
