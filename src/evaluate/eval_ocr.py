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
from src.ocr.postprocess import parse_plate, repair_plate_text, repair_shape_conflict
from src.ocr.preprocess import deskew_plate, shape_from_crop
from src.utils.common import PROJECT_ROOT, ensure_dir, imread_unicode
from src.utils.logger import get_logger

log = get_logger(__name__)

TEST_LABELS = PROJECT_ROOT / "dataset" / "ocr_dataset" / "labels" / "test.txt"
OUT_DIR = ensure_dir(PROJECT_ROOT / "results" / "evaluation" / "ocr")

OCR_MODELS = {
    "paddleocr": ("src.ocr.paddleocr_model", "PaddleOCRModel"),
    "crnn": ("src.ocr.crnn.model", "CRNNModel"),
    "vietocr": ("src.ocr.vietocr.model", "VietOCRModel"),
}


def evaluate_ocr(key: str, labels: list, limit: int = 0) -> dict:
    import importlib

    module_name, cls_name = OCR_MODELS[key]
    module = importlib.import_module(module_name)
    OcrCls = getattr(module, cls_name)
    ocr = OcrCls()  # weights mặc định

    pairs = labels if limit == 0 else labels[:limit]
    targets = [t for _, t in pairs]
    preds_raw, preds_post, targets_post = [], [], []
    valid_flags: list[bool] = []

    for img_path, target in pairs:
        image = deskew_plate(imread_unicode(img_path))
        # Cùng nguồn shape với pipeline inference.
        shape = shape_from_crop(image)
        try:
            result = ocr.recognize(image, plate_shape=shape)
            text = result.text
            char_confs = result.char_confidences
        except Exception as e:
            log.warning("Lỗi đọc %s: %s", img_path.name, e)
            text = ""
            char_confs = []

        preds_raw.append(text)

        # Canonical hoá GIỐNG pipeline: repair text → parse → repair shape conflict.
        repaired, _ = repair_plate_text(text, char_confs)
        plate = parse_plate(repaired, plate_shape=shape)
        conflict_text, _ = repair_shape_conflict(repaired, char_confs, shape)
        if conflict_text != repaired:
            plate = parse_plate(conflict_text, plate_shape=shape)

        preds_post.append(plate.formatted)
        targets_post.append(parse_plate(target, plate_shape=shape).formatted)
        valid_flags.append(plate.is_valid)

    n = len(preds_post)
    result = {
        "model": key,
        "n_samples": n,
        "cer_raw": round(cer(preds_raw, targets), 6),
        "cer_post": round(cer(preds_post, targets_post), 6),
        "acc_raw": round(accuracy(preds_raw, targets), 6),
        "acc_post": round(accuracy(preds_post, targets_post), 6),
        "valid_rate_post": round(sum(valid_flags) / n, 6) if n else 0.0,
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
