"""Đánh giá 3 mô hình OCR trên test set: CER, Accuracy (trước/sau post-process).

Bộ mô hình: CRNN-baseline (scratch), VietOCR (clean), PARSeq (fine-tune).
Chạy:
    python -m src.evaluate.eval_ocr                 # all
    python -m src.evaluate.eval_ocr --model vietocr
    python -m src.evaluate.eval_ocr --model crnn

Kết quả:
    results/evaluation/ocr/ocr_metrics.json
    results/evaluation/ocr/per_sample_<model>.csv

Mặc định dùng deskew + orientation TTA 0/90/180/270.
Tắt bằng --no-orientation.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.ocr_labels import read_ocr_labels
from src.evaluate.metrics import accuracy, cer
from src.ocr.postprocess import parse_plate, repair_plate_text, repair_shape_conflict
from src.ocr.preprocess import count_row_chars, shape_from_crop
from src.utils.common import PROJECT_ROOT, ensure_dir, imread_unicode
from src.utils.logger import get_logger

log = get_logger(__name__)

TEST_LABELS = PROJECT_ROOT / "dataset" / "ocr_dataset" / "labels" / "test.txt"
TRAIN_LABELS = PROJECT_ROOT / "dataset" / "ocr_dataset" / "labels" / "train.txt"
VAL_LABELS = PROJECT_ROOT / "dataset" / "ocr_dataset" / "labels" / "val.txt"
OUT_DIR = ensure_dir(PROJECT_ROOT / "results" / "evaluation" / "ocr")

OCR_MODELS = {
    "crnn": ("src.ocr.crnn.model", "CRNNModel"),
    "vietocr": ("src.ocr.vietocr.model", "VietOCRModel"),
    "parseq": ("src.ocr.parseq.model", "PARSeqModel"),
}
DEFAULT_WEIGHTS = {
    "crnn": "checkpoints/ocr/crnn_baseline_best.pth",
    "vietocr": "checkpoints/ocr/vietocr_clean_best.pth",
    "parseq": "checkpoints/ocr/parseq_best.pth",
}


def _clean_text_subset(labels: list) -> set[str]:
    """Text của test KHÔNG xuất hiện trong train/val — thước đo trung thực hơn."""
    seen: set[str] = set()
    for path in (TRAIN_LABELS, VAL_LABELS):
        if path.exists():
            seen.update(t for _, t in read_ocr_labels(path))
    return {t for _, t in labels if t not in seen}


def evaluate_ocr(
    key: str, labels: list, limit: int = 0, orientation: bool = True, weights: str | None = None
) -> dict:
    module_name, cls_name = OCR_MODELS[key]
    module = importlib.import_module(module_name)
    OcrCls = getattr(module, cls_name)
    weights = weights or DEFAULT_WEIGHTS.get(key)
    ocr = OcrCls(weights_path=str(PROJECT_ROOT / weights)) if weights else OcrCls()

    pairs = labels if limit == 0 else labels[:limit]
    targets = [t for _, t in pairs]
    preds_raw, preds_post, targets_post = [], [], []
    confs: list[float] = []
    valid_flags: list[bool] = []
    rows: list[dict] = []

    for img_path, target in pairs:
        image = imread_unicode(img_path)
        shape = shape_from_crop(image)
        try:
            if orientation:
                result = ocr.recognize_oriented(image, plate_shape=shape)
            else:
                result = ocr.recognize(image, plate_shape=shape)
            text = result.text
            char_confs = result.char_confidences
            conf = result.confidence
            shape_used = result.plate_shape or shape
            orientation_deg = int(result.orientation_deg)
            deskew_angle = float(result.deskew_angle)
        except Exception as e:  # pragma: no cover - log lỗi từng ảnh
            log.warning("Lỗi đọc %s: %s", img_path.name, e)
            text, char_confs, conf = "", [], 0.0
            shape_used = shape
            orientation_deg, deskew_angle = 0, 0.0

        # Hint số ký tự dòng trên/dưới (chỉ tin khi tách dòng đủ chắc).
        row_chars = None
        if shape_used != "wide":
            row_chars = count_row_chars(image)
            if orientation_deg == 180:
                row_chars = (row_chars[1], row_chars[0])
            elif orientation_deg in (90, 270):
                row_chars = None

        # Canonical hoá GIỐNG pipeline: repair text → parse → repair shape conflict.
        repaired, _ = repair_plate_text(text, char_confs)
        plate = parse_plate(repaired, plate_shape=shape_used, row_chars=row_chars)
        conflict_text, _ = repair_shape_conflict(
            repaired, char_confs, shape_used, row_chars=row_chars
        )
        if conflict_text != repaired:
            plate = parse_plate(conflict_text, plate_shape=shape_used, row_chars=row_chars)

        preds_raw.append(text)
        preds_post.append(plate.formatted)
        targets_post.append(
            parse_plate(target, plate_shape=shape_used, row_chars=row_chars).formatted
        )
        confs.append(float(conf))
        valid_flags.append(bool(plate.is_valid))
        rows.append(
            {
                "image": str(img_path.relative_to(PROJECT_ROOT)),
                "target": target,
                "pred_raw": text,
                "pred_post": plate.formatted,
                "confidence": round(float(conf), 6),
                "orientation": orientation_deg,
                "deskew_angle": round(deskew_angle, 2),
                "shape": shape_used,
                "row_chars": list(row_chars) if row_chars else [],
                "valid": int(bool(plate.is_valid)),
                "correct_raw": int(text == target),
                "correct_post": int(plate.formatted == targets_post[-1]),
            }
        )

    n = len(preds_post)
    clean_texts = _clean_text_subset(labels)
    clean_idx = [i for i, (_, t) in enumerate(pairs) if t in clean_texts]
    clean_pred = [preds_post[i] for i in clean_idx]
    clean_tgt = [targets_post[i] for i in clean_idx]

    result = {
        "model": key,
        "n_samples": n,
        "cer_raw": round(cer(preds_raw, targets), 6),
        "cer_post": round(cer(preds_post, targets_post), 6),
        "acc_raw": round(accuracy(preds_raw, targets), 6),
        "acc_post": round(accuracy(preds_post, targets_post), 6),
        "valid_rate_post": round(sum(valid_flags) / n, 6) if n else 0.0,
        "mean_confidence": round(sum(confs) / n, 6) if n else 0.0,
        "n_clean_text": len(clean_idx),
        "acc_clean_text": round(accuracy(clean_pred, clean_tgt), 6) if clean_idx else 0.0,
        "cer_clean_text": round(cer(clean_pred, clean_tgt), 6) if clean_idx else 0.0,
    }

    csv_path = OUT_DIR / f"per_sample_{key}.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["image"])
        writer.writeheader()
        writer.writerows(rows)

    log.info(
        "%s: CER raw=%.4f post=%.4f | Acc raw=%.4f post=%.4f | clean=%d acc=%.4f | conf=%.3f",
        key, result["cer_raw"], result["cer_post"], result["acc_raw"], result["acc_post"],
        result["n_clean_text"], result["acc_clean_text"], result["mean_confidence"],
    )
    ocr.unload()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="all", choices=["all", *OCR_MODELS.keys()])
    parser.add_argument("--limit", type=int, default=0, help="giới hạn số mẫu (0 = tất cả)")
    parser.add_argument("--no-orientation", action="store_true", help="tắt deskew + 4-rotation TTA")
    parser.add_argument("--weights", default=None, help="checkpoint cụ thể (mặc định theo wrapper)")
    args = parser.parse_args()

    labels = read_ocr_labels(TEST_LABELS)
    log.info("Test set OCR: %d mẫu", len(labels))

    keys = list(OCR_MODELS.keys()) if args.model == "all" else [args.model]
    results = {}
    out = OUT_DIR / "ocr_metrics.json"
    if out.exists():
        try:
            with open(out, encoding="utf-8") as f:
                results = json.load(f)
        except Exception:
            results = {}

    for key in keys:
        results[key] = evaluate_ocr(
            key, labels, args.limit, orientation=not args.no_orientation, weights=args.weights
        )

    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    log.info("→ %s", out)


if __name__ == "__main__":
    main()
