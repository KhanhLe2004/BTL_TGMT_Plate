"""Inference YOLOv11s — demo nhanh trên 1 ảnh.

Chạy:  python -m src.detection.yolov11s.predict --image path/to/img.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.detection.yolov11s.model import DEFAULT_WEIGHTS, YOLOv11sDetector
from src.utils.common import imread_unicode, imwrite_unicode
from src.utils.visualize import draw_boxes


def predict_image(image_path: str, weights: str = DEFAULT_WEIGHTS, conf: float = 0.25, save: str | None = None) -> list:
    img = imread_unicode(image_path)
    det = YOLOv11sDetector(weights)
    boxes = det.detect(img, conf_thresh=conf)

    if save:
        annotated = draw_boxes(img, [b.xyxy for b in boxes], confidences=[b.confidence for b in boxes])
        imwrite_unicode(save, annotated)
    return boxes


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLOv11s inference")
    parser.add_argument("--image", required=True)
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--save", default=None, help="đường dẫn lưu ảnh annotated")
    args = parser.parse_args()

    boxes = predict_image(args.image, args.weights, args.conf, args.save)
    print(f"Phát hiện {len(boxes)} biển số:")
    for i, b in enumerate(boxes, 1):
        print(f"  [{i}] ({b.x1:.0f},{b.y1:.0f},{b.x2:.0f},{b.y2:.0f}) conf={b.confidence:.3f}")
    if args.save:
        print(f"Ảnh annotated → {args.save}")


if __name__ == "__main__":
    main()
