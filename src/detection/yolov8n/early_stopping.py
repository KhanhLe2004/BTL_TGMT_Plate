"""Early stopping cho YOLOv8n: theo dõi mAP@0.5 trên val, patience=10.

Ultralytics tự dừng train khi `patience` epoch không cải thiện;
callback này ghi log chi tiết epoch best/dừng để vẽ biểu đồ báo cáo.
"""
from __future__ import annotations

from src.detection._yolo_common import BestMapTracker


class YOLOv8nEarlyStopping(BestMapTracker):
    """Early stopping: dừng khi mAP@0.5 không cải thiện 10 epoch liên tiếp."""

    def __init__(self, patience: int = 10) -> None:
        super().__init__(patience=patience)
