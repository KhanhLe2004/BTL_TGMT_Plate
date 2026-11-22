"""Train YOLOv8n baseline.

Chạy:  python -m src.detection.yolov8n.train
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.detection._yolo_common import train_from_config

CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "detection" / "yolov8n_baseline.yaml"


def main() -> None:
    train_from_config(CONFIG_PATH)


if __name__ == "__main__":
    main()
