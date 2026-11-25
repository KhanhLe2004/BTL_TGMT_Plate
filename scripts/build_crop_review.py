"""Tạo dữ liệu review crop (trước khi review OCR).

Chạy:
    python scripts/build_crop_review.py

Output:
    results/review_crop/crop_review_{train,val,test}.csv
    results/review_crop/summary.json

Mỗi dòng = 1 crop OCR. Cột crop_status để trống; review UI ghi GOOD/BAD/UNSURE.
Không sửa label/dataset.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.common import ensure_dir  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

log = get_logger(__name__)
SPLITS = ("train", "val", "test")
BAD_FLAGS = {
    "tiny", "small", "blurry", "dark", "low_contrast", "loose_crop",
    "det_low", "empty_target", "parse_invalid", "multi_plate",
}
COLS = [
    "idx", "split", "priority", "crop_status", "flags", "rel_path", "image",
    "name", "target", "v_conf", "c_conf", "shape",
    "crop_w", "crop_h", "crop_area_frac", "parent_boxes", "note",
]


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="dataset/data_add_processed")
    ap.add_argument("--ocr-review-dir", default="results/review_add")
    ap.add_argument("--out", default="results/review_crop")
    ap.add_argument("--force", action="store_true", help="bỏ trạng thái crop cũ")
    args = ap.parse_args()

    data_dir = ROOT / args.data_dir
    ocr_review_dir = ROOT / args.ocr_review_dir
    out_dir = ensure_dir(ROOT / args.out)

    man = {r["name"]: r for r in read_csv(data_dir / "manifest.csv")}
    summary: dict = {"splits": {}, "total": 0}

    for split in SPLITS:
        label_path = data_dir / "ocr" / "labels" / f"{split}.txt"
        review_path = ocr_review_dir / f"ocr_review_{split}.csv"
        if not label_path.exists() or not review_path.exists():
            log.warning("Thiếu %s hoặc %s — bỏ qua", label_path, review_path)
            continue
        reviews = {r["rel_path"]: r for r in read_csv(review_path)}
        old_path = out_dir / f"crop_review_{split}.csv"
        old = {r["rel_path"]: r for r in read_csv(old_path)} if old_path.exists() and not args.force else {}

        rows: list[dict] = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rel, target = line.split("\t")
            rel, target = rel.strip(), target.strip()
            name = Path(rel).name.rsplit("_p", 1)[0]
            rec = man.get(name)
            if rec is None:
                log.warning("Không có %s trong manifest", name)
                continue
            rv = reviews.get(rel, {})
            crop_path = data_dir / "ocr" / rel
            im = cv2.imread(str(crop_path)) if crop_path.exists() else None
            ch, cw = (im.shape[:2] if im is not None else (0, 0))
            pw, ph = int(rec.get("w") or 0), int(rec.get("h") or 0)
            frac = (cw * ch) / (pw * ph) if pw and ph else 0.0
            flags = [x for x in (rv.get("flags") or "").split(";") if x]
            flags_set = set(flags)
            try:
                v_conf = float(rv.get("v_conf") or 0)
                c_conf = float(rv.get("c_conf") or 0)
            except ValueError:
                v_conf = c_conf = 0.0
            try:
                parent_boxes = int(rec.get("n_boxes") or 0)
            except ValueError:
                parent_boxes = 0

            p0_flags = BAD_FLAGS | {"recovered"}
            if (
                flags_set & p0_flags
                or parent_boxes >= 3
                or frac >= 0.12
            ):
                priority = 0
            elif (
                flags_set & {"manual", "relabeled", "v_c_disagree", "pseudo_low"}
                or v_conf < 0.70
                or c_conf < 0.70
            ):
                priority = 1
            else:
                priority = 2

            oldrow = old.get(rel, {})
            rows.append({
                "idx": 0,
                "split": split,
                "priority": priority,
                "crop_status": oldrow.get("crop_status", ""),
                "flags": ";".join(flags),
                "rel_path": rel,
                "image": str(crop_path.relative_to(ROOT)) if crop_path.exists() else "",
                "name": name,
                "target": target,
                "v_conf": rv.get("v_conf", ""),
                "c_conf": rv.get("c_conf", ""),
                "shape": rv.get("shape", ""),
                "crop_w": cw,
                "crop_h": ch,
                "crop_area_frac": f"{frac:.4f}",
                "parent_boxes": parent_boxes,
                "note": oldrow.get("note", ""),
            })

        rows.sort(key=lambda r: (int(r["priority"]), r["rel_path"]))
        for i, r in enumerate(rows):
            r["idx"] = i
        with open(out_dir / f"crop_review_{split}.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            w.writeheader()
            w.writerows(rows)

        summary["splits"][split] = {
            "crops": len(rows),
            "priority": dict(Counter(int(r["priority"]) for r in rows)),
            "crop_status": dict(Counter((r["crop_status"] or "blank") for r in rows)),
        }
        summary["total"] += len(rows)
        log.info("%s: %d crop | priority=%s | status=%s",
                 split, len(rows), summary["splits"][split]["priority"],
                 summary["splits"][split]["crop_status"])

    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("XONG: %d crop -> %s", summary["total"], out_dir)
    log.info("Chạy UI: $env:CROP_REVIEW_DIR='%s'; $env:CROP_REVIEW_PORT='8503'; python scripts/crop_review_ui.py",
             args.out)


if __name__ == "__main__":
    main()
