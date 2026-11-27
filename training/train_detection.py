"""Điểm vào train 3 mô hình DETECTION của báo cáo.

Chạy:
    python training/train_detection.py --model yolov8n_scratch  # baseline from scratch
    python training/train_detection.py --model yolov8n          # transfer (COCO)
    python training/train_detection.py --model yolov11s         # transfer (COCO)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

MODELS = {"yolov8n", "yolov11s", "yolov8n_scratch"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train mô hình detection biển số")
    parser.add_argument("--model", required=True, choices=sorted(MODELS), help="tên mô hình cần train")
    args = parser.parse_args()

    if args.model in ("yolov8n", "yolov11s", "yolov8n_scratch"):
        # Engine Ultralytics — mỗi model có thư mục riêng trong src/detection/
        if args.model == "yolov8n":
            from src.detection.yolov8n.train import main as train_main

            train_main()
        elif args.model == "yolov8n_scratch":
            from src.detection.yolov8n.train import main as train_main

            train_main(PROJECT_ROOT / "configs" / "detection" / "yolov8n_scratch.yaml")
        else:
            from src.detection.yolov11s.train import main as train_main

            train_main()


if __name__ == "__main__":
    main()
