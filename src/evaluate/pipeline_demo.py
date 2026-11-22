"""Sinh ảnh minh hoạ QUY TRÌNH XỬ LÝ ẢNH từng bước → results/pipeline/.

Với mỗi ảnh mẫu, tạo 1 grid gồm 5 bước:
  [1] Ảnh gốc → [2] Detection (box) → [3] Crop biển số
  → [4] Tiền xử lý OCR → [5] Kết quả (box + biển số đã đọc)

Chạy:  python -m src.evaluate.pipeline_demo [--images 6]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from src.pipeline.end_to_end import annotate_result, crop_plate, run_pipeline
from src.utils.common import PROJECT_ROOT, ensure_dir, imread_unicode, resize_pad
from src.utils.logger import get_logger
from src.utils.pipeline_viz import create_step_grid

log = get_logger(__name__)

TEST_IMAGES = PROJECT_ROOT / "dataset" / "detection_dataset" / "images" / "test"
OUT_DIR = ensure_dir(PROJECT_ROOT / "results" / "pipeline")

# Tổ hợp mặc định (tự chọn checkpoint tốt nhất sau khi train)
DETECTOR = ("src.detection.yolov8n.model", "YOLOv8nDetector", "checkpoints/detection/yolov8n_best.pt")
OCR = ("src.ocr.crnn.model", "CRNNModel")


def _instantiate(spec: tuple) -> object:
    import importlib

    module = importlib.import_module(spec[0])
    cls = getattr(module, spec[1])
    if len(spec) == 3:
        return cls(str(PROJECT_ROOT / spec[2]))
    return cls()


def build_steps(image: np.ndarray, det, ocr) -> list[tuple[str, np.ndarray]]:
    """Chạy pipeline và dựng 5 bước minh hoạ."""
    result = run_pipeline(image, det, ocr)

    steps: list[tuple[str, np.ndarray]] = [("1. Ảnh gốc", image)]

    # 2. Detection
    det_img = image.copy()
    for p in result.plates:
        x1, y1, x2, y2 = (int(v) for v in p.box.xyxy)
        cv2.rectangle(det_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(det_img, f"{p.detect_confidence:.2f}", (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    steps.append((f"2. Detection ({result.detector_name})", det_img))

    # 3 + 4 + 5 theo từng biển số (lấy tối đa 1 để grid gọn)
    if result.plates:
        p = result.plates[0]
        crop = crop_plate(image, p.box)
        steps.append(("3. Crop biển số", crop))

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        pre = resize_pad(gray, (32, 128))
        steps.append(("4. Tiền xử lý OCR (32×128)", cv2.cvtColor(pre, cv2.COLOR_GRAY2BGR)))

    steps.append((f"5. Kết quả ({result.ocr_name})", annotate_result(result)))
    return steps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=int, default=6)
    parser.add_argument("--detector", choices=["yolov8n", "yolov11s", "retinanet"], default="yolov8n")
    parser.add_argument("--ocr", choices=["paddleocr", "crnn", "vietocr"], default="crnn")
    args = parser.parse_args()

    detectors = {
        "yolov8n": ("src.detection.yolov8n.model", "YOLOv8nDetector", "checkpoints/detection/yolov8n_best.pt"),
        "yolov11s": ("src.detection.yolov11s.model", "YOLOv11sDetector", "checkpoints/detection/yolov11s_best.pt"),
        "retinanet": ("src.detection.retinanet.model", "RetinaNetDetector", "checkpoints/detection/retinanet_best.pth"),
    }
    ocrs = {
        "paddleocr": ("src.ocr.paddleocr_model", "PaddleOCRModel"),
        "crnn": ("src.ocr.crnn.model", "CRNNModel"),
        "vietocr": ("src.ocr.vietocr.model", "VietOCRModel"),
    }

    det = _instantiate(detectors[args.detector])
    ocr = _instantiate(ocrs[args.ocr])

    files = sorted(list(TEST_IMAGES.glob("*.jpg")) + list(TEST_IMAGES.glob("*.png")))[: args.images]
    for i, f in enumerate(files, 1):
        image = imread_unicode(f)
        steps = build_steps(image, det, ocr)
        out = OUT_DIR / f"{args.detector}_{args.ocr}_{f.stem}.png"
        create_step_grid(steps, str(out), per_row=5, target_h=200)
        log.info("→ %s", out)

    det.unload()
    ocr.unload()


if __name__ == "__main__":
    main()
