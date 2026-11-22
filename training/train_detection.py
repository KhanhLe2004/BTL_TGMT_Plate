"""Điểm vào train 3 mô hình DETECTION.

Chạy:
    python training/train_detection.py --model yolov8n     # baseline
    python training/train_detection.py --model yolov11s    # fine-tune 1
    python training/train_detection.py --model retinanet   # fine-tune 2 (tự build)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

MODELS = {"yolov8n", "yolov11s", "retinanet"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train mô hình detection biển số")
    parser.add_argument("--model", required=True, choices=sorted(MODELS), help="tên mô hình cần train")
    parser.add_argument("--resume", action="store_true", help="resume từ checkpoint last (retinanet)")
    args = parser.parse_args()

    if args.model in ("yolov8n", "yolov11s"):
        # Engine Ultralytics — mỗi model có thư mục riêng trong src/detection/
        if args.model == "yolov8n":
            from src.detection.yolov8n.train import main as train_main
        else:
            from src.detection.yolov11s.train import main as train_main
        train_main()
    elif args.model == "retinanet":
        from src.detection.retinanet.train import main as train_main

        # Tự resume nếu có checkpoint last (train bị crash giữa chừng)
        last = PROJECT_ROOT / "checkpoints" / "detection" / "retinanet_last.pth"
        resume = args.resume or last.exists()
        train_main(resume=resume)


if __name__ == "__main__":
    main()
