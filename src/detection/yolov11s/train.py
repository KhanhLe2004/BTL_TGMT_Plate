"""Train YOLOv11s fine-tune.

Chạy:  python -m src.detection.yolov11s.train
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.detection._yolo_common import train_from_config

CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "detection" / "yolov11s_finetune.yaml"


def main() -> None:
    train_from_config(CONFIG_PATH)


if __name__ == "__main__":
    main()
