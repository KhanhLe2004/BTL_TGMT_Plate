"""Benchmark tốc độ cho bộ 3 detector × 3 OCR của báo cáo.

Bộ mô hình:
  - Detector: YOLOv8n-scratch (baseline), YOLOv8n-COCO, YOLOv11s-COCO.
  - OCR: CRNN-baseline (scratch), VietOCR (pretrained), PARSeq (pretrained).

Chạy:  python -m src.evaluate.benchmark [--images N]
Kết quả: results/evaluation/benchmark/benchmark.json
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.pipeline.end_to_end import run_pipeline
from src.utils.common import PROJECT_ROOT, ensure_dir, imread_unicode
from src.utils.logger import get_logger

log = get_logger(__name__)

TEST_IMAGES = PROJECT_ROOT / "dataset" / "detection_dataset" / "images" / "test"
OUT_DIR = ensure_dir(PROJECT_ROOT / "results" / "evaluation" / "benchmark")

DETECTORS = {
    "yolov8n_scratch": ("src.detection.yolov8n.model", "YOLOv8nDetector", "checkpoints/detection/yolov8n_scratch_best.pt"),
    "yolov8n": ("src.detection.yolov8n.model", "YOLOv8nDetector", "checkpoints/detection/yolov8n_best.pt"),
    "yolov11s": ("src.detection.yolov11s.model", "YOLOv11sDetector", "checkpoints/detection/yolov11s_best.pt"),
}
OCR_MODELS = {
    "crnn": ("src.ocr.crnn.model", "CRNNModel", "checkpoints/ocr/crnn_baseline_best.pth"),
    "vietocr": ("src.ocr.vietocr.model", "VietOCRModel", "checkpoints/ocr/vietocr_60ep_best.pth"),
    "parseq": ("src.ocr.parseq.model", "PARSeqModel", "checkpoints/ocr/parseq_60ep_best.pth"),
}


def _instantiate(spec: tuple) -> object:
    module = importlib.import_module(spec[0])
    cls = getattr(module, spec[1])
    if len(spec) == 3:  # mô hình có checkpoint riêng
        return cls(str(PROJECT_ROOT / spec[2]))
    return cls()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=int, default=30, help="số ảnh test benchmark")
    args = parser.parse_args()

    files = sorted(list(TEST_IMAGES.glob("*.jpg")) + list(TEST_IMAGES.glob("*.png")))[: args.images]
    if not files:
        log.error("Không có ảnh test")
        return
    log.info("Benchmark trên %d ảnh", len(files))

    result: dict = {"images": len(files), "detectors": {}, "ocr": {}, "combinations": []}

    # ---------- Từng detector ----------
    for key, spec in DETECTORS.items():
        weights = PROJECT_ROOT / spec[2]
        if not weights.exists():
            log.warning("Bỏ qua detector %s (chưa có checkpoint)", key)
            continue
        det = _instantiate(spec)
        # Warm-up: lần suy luận đầu thường chậm do CUDA/kernel; không tính vào mean.
        det.detect(imread_unicode(files[0]))
        times = []
        for f in files:
            img = imread_unicode(f)
            t0 = time.perf_counter()
            det.detect(img)
            times.append((time.perf_counter() - t0) * 1000)
        result["detectors"][key] = {"mean_ms": round(float(np.mean(times)), 2), "fps": round(1000 / float(np.mean(times)), 1)}
        det.unload()

    # ---------- Từng OCR ----------
    for key, spec in OCR_MODELS.items():
        weights = PROJECT_ROOT / spec[2]
        if not weights.exists():
            log.warning("Bỏ qua OCR %s (chưa có checkpoint: %s)", key, weights)
            continue
        try:
            ocr = _instantiate(spec)
        except Exception as e:
            log.warning("Bỏ qua OCR %s: %s", key, e)
            continue
        # Crop thử từ ảnh test
        crops = []
        import cv2

        for f in files[:10]:
            img = imread_unicode(f)
            h, w = img.shape[:2]
            crops.append(img[int(h * 0.3) : int(h * 0.5), int(w * 0.2) : int(w * 0.8)])
        # Warm-up trước khi đo.
        if crops:
            ocr.recognize(crops[0])
        times = []
        for c in crops:
            t0 = time.perf_counter()
            ocr.recognize(c)
            times.append((time.perf_counter() - t0) * 1000)
        result["ocr"][key] = {"mean_ms": round(float(np.mean(times)), 2), "fps": round(1000 / float(np.mean(times)), 1)}
        ocr.unload()

    # ---------- Tổ hợp detector×OCR end-to-end ----------
    for dkey, dspec in DETECTORS.items():
        if not (PROJECT_ROOT / dspec[2]).exists():
            continue
        det = _instantiate(dspec)
        for okey, ospec in OCR_MODELS.items():
            if not (PROJECT_ROOT / ospec[2]).exists():
                continue
            try:
                ocr = _instantiate(ospec)
            except Exception:
                continue
            # Warm-up tổ hợp trước khi đo.
            run_pipeline(imread_unicode(files[0]), det, ocr)
            total_times = []
            for f in files[:10]:
                img = imread_unicode(f)
                t0 = time.perf_counter()
                run_pipeline(img, det, ocr)
                total_times.append((time.perf_counter() - t0) * 1000)
            mean_ms = float(np.mean(total_times))
            log.info("%s + %s: %.1f ms/ảnh", dkey, okey, mean_ms)
            result["combinations"].append(
                {"detector": dkey, "ocr": okey, "mean_ms": round(mean_ms, 2)}
            )
            ocr.unload()
        det.unload()

    out = OUT_DIR / "benchmark.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    log.info("→ %s", out)


if __name__ == "__main__":
    main()
