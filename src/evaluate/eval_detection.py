"""Đánh giá 3 detector trên test set: mAP@0.5, mAP@0.5:0.95, P, R, FPS.

Bộ mô hình: YOLOv8n-scratch (baseline), YOLOv8n-COCO, YOLOv11s-COCO.
Chạy:  python -m src.evaluate.eval_detection [--model all|yolov8n_scratch|yolov8n|yolov11s]
Kết quả: results/evaluation/detection/detection_metrics.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.detection.utils import xywhn2xyxy
from src.evaluate.metrics import compute_map, compute_pr_at_conf
from src.utils.common import PROJECT_ROOT, ensure_dir, imread_unicode
from src.utils.logger import get_logger

log = get_logger(__name__)

TEST_IMAGES = PROJECT_ROOT / "dataset" / "detection_dataset" / "images" / "test"
TEST_LABELS = PROJECT_ROOT / "dataset" / "detection_dataset" / "labels" / "test"
OUT_DIR = ensure_dir(PROJECT_ROOT / "results" / "evaluation" / "detection")

DETECTORS = {
    "yolov8n_scratch": {
        "cls": "src.detection.yolov8n.model",
        "name": "YOLOv8nDetector",
        "weights": PROJECT_ROOT / "checkpoints" / "detection" / "yolov8n_scratch_best.pt",
    },
    "yolov8n": {
        "cls": "src.detection.yolov8n.model",
        "name": "YOLOv8nDetector",
        "weights": PROJECT_ROOT / "checkpoints" / "detection" / "yolov8n_best.pt",
    },
    "yolov11s": {
        "cls": "src.detection.yolov11s.model",
        "name": "YOLOv11sDetector",
        "weights": PROJECT_ROOT / "checkpoints" / "detection" / "yolov11s_best.pt",
    },
}


def load_ground_truth() -> tuple[list, list]:
    """Đọc GT test: (danh sách ảnh, danh sách list[Box])."""
    files = sorted(list(TEST_IMAGES.glob("*.jpg")) + list(TEST_IMAGES.glob("*.png")))
    gts, valid_files = [], []
    for f in files:
        lbl = TEST_LABELS / f"{f.stem}.txt"
        boxes = []
        if lbl.exists():
            img = imread_unicode(f)
            with open(lbl, encoding="utf-8") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) >= 5:
                        boxes.append(xywhn2xyxy(" ".join(parts), img.shape[1], img.shape[0]))
        gts.append(boxes)
        valid_files.append(f)
    return valid_files, gts


def evaluate_detector(key: str, files: list, gts: list, conf_thresh: float = 0.25) -> dict:
    import importlib

    spec = DETECTORS[key]
    module = importlib.import_module(spec["cls"])
    DetectorCls = getattr(module, spec["name"])
    detector = DetectorCls(str(spec["weights"]))

    preds = []
    times = []
    for f in files:
        image = imread_unicode(f)
        t0 = time.perf_counter()
        boxes = detector.detect(image, conf_thresh=0.05)  # conf thấp để tính mAP chuẩn
        times.append(time.perf_counter() - t0)
        preds.append(boxes)

    # Warm-up GPU trước khi đo FPS; đo trên toàn bộ test set (không hard-code 30).
    image = imread_unicode(files[0])
    for _ in range(3):
        detector.detect(image, conf_thresh=0.05)
    t0 = time.perf_counter()
    timed = 0
    for f in files:
        detector.detect(imread_unicode(f), conf_thresh=conf_thresh)
        timed += 1
    fps = timed / (time.perf_counter() - t0)

    map50 = compute_map(preds, gts, iou_thresh=0.5, conf_thresh=0.05)
    map75 = compute_map(preds, gts, iou_thresh=0.75, conf_thresh=0.05)
    # COCO-style mAP@0.5:0.95 (11-point AP ở từng ngưỡng IoU).
    map5095 = float(np.mean([
        compute_map(preds, gts, iou_thresh=t, conf_thresh=0.05)["mAP"]
        for t in np.arange(0.5, 1.0, 0.05)
    ]))
    pr = compute_pr_at_conf(preds, gts, iou_thresh=0.5, conf_thresh=conf_thresh)

    result = {
        "model": key,
        "mAP50": map50["mAP"],
        "mAP75": map75["mAP"],
        "mAP50_95": map5095,
        "precision": pr["precision"],
        "recall": pr["recall"],
        "fps": round(float(fps), 2),
        "avg_time_ms": round(float(np.mean(times)) * 1000, 2),
        "n_images": len(files),
        "n_gt": pr["n_gt"],
        "tp": pr["tp"],
        "fp": pr["fp"],
    }
    log.info(
        "%s: mAP@0.5=%.4f mAP@0.5:0.95=%.4f mAP@0.75=%.4f P=%.4f R=%.4f FPS=%.1f",
        key, result["mAP50"], result["mAP50_95"], result["mAP75"], result["precision"],
        result["recall"], result["fps"],
    )
    detector.unload()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="all", choices=["all", *DETECTORS.keys()])
    args = parser.parse_args()

    files, gts = load_ground_truth()
    log.info("Test set: %d ảnh, %d biển số GT", len(files), sum(len(g) for g in gts))

    keys = list(DETECTORS.keys()) if args.model == "all" else [args.model]
    results = {}
    for key in keys:
        weights = DETECTORS[key]["weights"]
        if not weights.exists():
            log.warning("Chưa có checkpoint %s — bỏ qua. Train trước: python training/train_detection.py --model %s", weights, key)
            continue
        results[key] = evaluate_detector(key, files, gts)

    out = OUT_DIR / "detection_metrics.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    log.info("→ %s", out)


if __name__ == "__main__":
    main()
