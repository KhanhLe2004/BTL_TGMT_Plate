"""So sánh nhiều checkpoint OCR trên val/test — chọn model tốt nhất.

Ví dụ:
    python scripts/compare_ocr_checkpoints.py --model vietocr \
        --weights checkpoints/ocr/vietocr_best_v1.pth checkpoints/ocr/vietocr_clean_best.pth
    python scripts/compare_ocr_checkpoints.py --model crnn --split val \
        --weights checkpoints/ocr/crnn_best_v1.pth checkpoints/ocr/crnn_v2_best.pth

Không deskew; layout do model tự chọn (VietOCR maxconf / CRNN heuristic).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.data.ocr_labels import read_ocr_labels
from src.evaluate.metrics import accuracy, cer
from src.utils.common import PROJECT_ROOT, ensure_dir, imread_unicode
from src.utils.logger import get_logger

log = get_logger(__name__)

SPLITS = {
    "val": PROJECT_ROOT / "dataset" / "ocr_dataset" / "labels" / "val.txt",
    "test": PROJECT_ROOT / "dataset" / "ocr_dataset" / "labels" / "test.txt",
}
OUT = ensure_dir(PROJECT_ROOT / "results" / "evaluation" / "ocr")


def _meta(path: Path) -> dict:
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        return {
            "epoch": ck.get("epoch"),
            "best_metric": ck.get("best_metric"),
            "img": (ck.get("config", {}).get("train") or {}),
        }
    except Exception:
        return {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["vietocr", "crnn"])
    parser.add_argument("--weights", nargs="+", required=True)
    parser.add_argument("--split", default="test", choices=list(SPLITS))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    labels = read_ocr_labels(SPLITS[args.split])
    if args.limit:
        labels = labels[: args.limit]
    targets = [t for _, t in labels]
    images = [imread_unicode(p) for p, _ in labels]
    log.info("So sánh %s trên %s: %d mẫu", args.model, args.split, len(labels))

    if args.model == "vietocr":
        from src.ocr.vietocr.model import VietOCRModel as Cls
    else:
        from src.ocr.crnn.model import CRNNModel as Cls

    results = []
    for w in args.weights:
        path = Path(w)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if not path.exists():
            log.warning("Bỏ qua %s (không tồn tại)", path)
            continue
        ocr = Cls(weights_path=str(path))
        ocr.load()
        preds = [ocr.recognize(img).text for img in images]
        row = {
            "weights": str(path.relative_to(PROJECT_ROOT)),
            "acc": round(accuracy(preds, targets), 6),
            "cer": round(cer(preds, targets), 6),
            "meta": _meta(path),
        }
        log.info("%s | acc=%.4f cer=%.4f", path.name, row["acc"], row["cer"])
        results.append(row)
        ocr.unload()

    out = OUT / f"compare_{args.model}_{args.split}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    log.info("→ %s", out)


if __name__ == "__main__":
    main()
