"""Tune layout policy/margin cho VietOCR trên val (không dùng test để tune).

Chạy:
    python scripts/tune_layout_vietocr.py \
        --weights checkpoints/ocr/vietocr_clean_best.pth --split val

In ra accuracy/CER cho:
  - maxconf
  - shape heuristic
  - shape + margin (quét margin)
và lưu JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.data.ocr_labels import read_ocr_labels
from src.evaluate.metrics import accuracy, cer
from src.ocr.preprocess import layout_variants, shape_from_crop
from src.ocr.vietocr.model import VietOCRModel
from src.utils.common import PROJECT_ROOT, ensure_dir, imread_unicode
from src.utils.logger import get_logger

log = get_logger(__name__)

SPLITS = {
    "val": PROJECT_ROOT / "dataset" / "ocr_dataset" / "labels" / "val.txt",
    "test": PROJECT_ROOT / "dataset" / "ocr_dataset" / "labels" / "test.txt",
}
OUT = ensure_dir(PROJECT_ROOT / "results" / "evaluation" / "ocr")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--split", default="val", choices=list(SPLITS))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    labels = read_ocr_labels(SPLITS[args.split])
    if args.limit:
        labels = labels[: args.limit]
    targets = [t for _, t in labels]

    ocr = VietOCRModel(weights_path=args.weights)
    ocr.load()
    rows = []
    for img_path, target in labels:
        image = imread_unicode(img_path)
        variants = layout_variants(image)
        texts, confs = [], []
        for v in variants:
            text, conf, _ = ocr._greedy_decode(ocr._to_tensor(v))
            texts.append(text)
            confs.append(conf)
        if len(texts) == 1:
            texts.append(texts[0])
            confs.append(confs[0])
        rows.append(
            {
                "target": target,
                "wide": texts[0],
                "split": texts[1],
                "cw": confs[0],
                "cs": confs[1],
                "shape": shape_from_crop(image),
            }
        )
    ocr.unload()

    def eval_policy(fn) -> dict:
        preds = [fn(r) for r in rows]
        return {"acc": round(accuracy(preds, targets), 6), "cer": round(cer(preds, targets), 6)}

    results = {
        "weights": args.weights,
        "split": args.split,
        "n": len(rows),
        "maxconf": eval_policy(lambda r: r["split"] if r["cs"] >= r["cw"] else r["wide"]),
        "shape_heuristic": eval_policy(lambda r: r["wide"] if r["shape"] == "wide" else r["split"]),
    }
    for m in [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]:
        def fn(r, m=m):
            if r["shape"] == "wide":
                return r["split"] if r["cs"] > r["cw"] + m else r["wide"]
            return r["wide"] if r["cw"] > r["cs"] + m else r["split"]
        results[f"shape_margin_{m:.2f}"] = eval_policy(fn)

    out = OUT / f"layout_tune_vietocr_{args.split}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    for k, v in results.items():
        if isinstance(v, dict):
            log.info("%-22s acc=%.4f cer=%.4f", k, v["acc"], v["cer"])
    log.info("→ %s", out)


if __name__ == "__main__":
    main()
