"""Đánh giá 3 mô hình OCR trên test set: CER, Accuracy (trước/sau post-process).

Chạy:  python -m src.evaluate.eval_ocr [--model all|paddleocr|crnn|vietocr]
Kết quả: results/evaluation/ocr/ocr_metrics.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.ocr_labels import read_ocr_labels
from src.evaluate.metrics import accuracy, cer
from src.ocr.postprocess import parse_plate, shape_from_ratio
from src.utils.common import PROJECT_ROOT, ensure_dir, imread_unicode
from src.utils.logger import get_logger

log = get_logger(__name__)

TEST_LABELS = PROJECT_ROOT / "dataset" / "ocr_dataset" / "labels" / "test.txt"
OUT_DIR = ensure_dir(PROJECT_ROOT / "results" / "evaluation" / "ocr")

# Hình dạng THẬT của biển từ bbox trong dataset detection (xe_XXXX_pN → box N)
_DET_LABELS_DIR = PROJECT_ROOT / "dataset" / "detection_dataset" / "labels"

OCR_MODELS = {
    "paddleocr": ("src.ocr.paddleocr_model", "PaddleOCRModel"),
    "crnn": ("src.ocr.crnn.model", "CRNNModel"),
    "vietocr": ("src.ocr.vietocr.model", "VietOCRModel"),
}


def load_bbox_shapes() -> dict[str, str]:
    """Map tên crop OCR (xe_XXXX_pN.jpg) → hình dạng biển từ bbox detection gốc."""
    import re

    shapes: dict[str, str] = {}
    for lbl in list(_DET_LABELS_DIR.glob("train/*.txt")) + list(_DET_LABELS_DIR.glob("val/*.txt")) + list(_DET_LABELS_DIR.glob("test/*.txt")):
        if lbl.name == "classes.txt":
            continue
        with open(lbl, encoding="utf-8") as f:
            lines = [l for l in f if l.strip()]
        for i, line in enumerate(lines):
            parts = line.split()
            if len(parts) >= 5:
                w, h = float(parts[3]), float(parts[4])
                shapes[f"{lbl.stem}_p{i}.jpg"] = shape_from_ratio(w / max(h, 1e-9))
    return shapes


def evaluate_ocr(key: str, labels: list, limit: int = 0) -> dict:
    import importlib

    module_name, cls_name = OCR_MODELS[key]
    module = importlib.import_module(module_name)
    OcrCls = getattr(module, cls_name)
    ocr = OcrCls()  # weights mặc định

    pairs = labels if limit == 0 else labels[:limit]
    targets = [t for _, t in pairs]

    preds_raw, preds_post = [], []
    bbox_shapes = load_bbox_shapes()
    for img_path, _ in pairs:
        image = imread_unicode(img_path)
        # Ưu tiên hình dạng từ bbox detection gốc; fallback đo vùng biển sáng
        from src.ocr.preprocess import measure_plate_ratio

        shape = bbox_shapes.get(img_path.name) or shape_from_ratio(measure_plate_ratio(image))
        try:
            result = ocr.recognize(image, plate_shape=shape)
            text = result.text
        except Exception as e:
            log.warning("Lỗi đọc %s: %s", img_path.name, e)
            text = ""
        preds_raw.append(text)
        preds_post.append(parse_plate(text, plate_shape=shape).cleaned)

    result = {
        "model": key,
        "n_samples": len(pairs),
        "cer_raw": round(cer(preds_raw, targets), 6),
        "cer_post": round(cer(preds_post, targets), 6),
        "acc_raw": round(accuracy(preds_raw, targets), 6),
        "acc_post": round(accuracy(preds_post, targets), 6),
        "valid_rate_post": round(sum(1 for p in preds_post if parse_plate(p).is_valid) / len(preds_post), 6),
    }
    log.info(
        "%s: CER raw=%.4f post=%.4f | Acc raw=%.4f post=%.4f",
        key, result["cer_raw"], result["cer_post"], result["acc_raw"], result["acc_post"],
    )
    ocr.unload()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="all", choices=["all", *OCR_MODELS.keys()])
    parser.add_argument("--limit", type=int, default=0, help="giới hạn số mẫu (0 = tất cả)")
    args = parser.parse_args()

    labels = read_ocr_labels(TEST_LABELS)
    log.info("Test set OCR: %d mẫu", len(labels))

    keys = list(OCR_MODELS.keys()) if args.model == "all" else [args.model]
    results = {}
    for key in keys:
        results[key] = evaluate_ocr(key, labels, args.limit)

    out = OUT_DIR / "ocr_metrics.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    log.info("→ %s", out)


if __name__ == "__main__":
    main()
