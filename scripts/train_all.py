"""Train TUẦN TỰ toàn bộ mô hình (chạy từng model một để tránh OOM).

Chạy:  python scripts/train_all.py [--skip yolov8n,yolov11s,...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

STEPS = [
    ("yolov8n", "src.detection.yolov8n.train"),
    ("yolov11s", "src.detection.yolov11s.train"),
    ("retinanet", "src.detection.retinanet.train"),
    ("crnn", "src.ocr.crnn.train"),
    ("vietocr", "src.ocr.vietocr.train"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip", default="", help="danh sách model cần bỏ qua, phân cách bằng dấu phẩy")
    args = parser.parse_args()
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}

    import importlib

    for name, module_name in STEPS:
        if name in skip:
            print(f"\n⏭ Bỏ qua {name}")
            continue
        print(f"\n{'=' * 60}\n▶ Train {name}\n{'=' * 60}")
        module = importlib.import_module(module_name)
        module.main()
        print(f"\n✅ XONG {name}")


if __name__ == "__main__":
    main()
