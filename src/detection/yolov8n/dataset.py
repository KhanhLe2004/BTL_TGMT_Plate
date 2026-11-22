"""Kiểm tra dataset cho YOLOv8n (dùng chung data.yaml)."""
from __future__ import annotations

from pathlib import Path

from src.detection._yolo_common import validate_dataset

CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "detection" / "yolov8n_baseline.yaml"


def check() -> Path:
    """In thống kê dataset, trả về data.yaml resolved."""
    return validate_dataset(CONFIG_PATH)


if __name__ == "__main__":
    check()
