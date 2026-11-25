"""Merge data_add_processed vào dataset chính (OCR + detection), KHÔNG đổi split.

Dry-run:
    python scripts/merge_add_data.py

Apply:
    python scripts/merge_add_data.py --apply

- Copy OCR crops/ảnh detection + label.
- Append OCR label lines vào dataset/ocr_dataset/labels/<split>.txt.
- Backup label trước khi ghi.
- Không sửa test/val/train hiện có, không rebuild group split, không retrain.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.common import ensure_dir  # noqa: E402
from src.utils.logger import get_logger, setup_logger  # noqa: E402

log = get_logger(__name__)
SPLITS = ["train", "val", "test"]


def ids_from_images(root: Path, pattern: str) -> set[int]:
    ids = set()
    if not root.exists():
        return ids
    for p in root.rglob("*.jpg"):
        m = re.match(pattern, p.stem)
        if m:
            ids.add(int(m.group(1)))
    return ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="dataset/data_add_processed")
    ap.add_argument("--dst-ocr", default="dataset/ocr_dataset")
    ap.add_argument("--dst-det", default="dataset/detection_dataset")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    src = ROOT / args.src
    dst_ocr = ROOT / args.dst_ocr
    dst_det = ROOT / args.dst_det
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    work = ensure_dir(ROOT / "dataset" / f"merge_add_{stamp}")
    backup = ensure_dir(work / "backup")
    log_file = work / "merge.log"
    global log
    log = setup_logger("merge_add_data", log_file=log_file)

    # ---------- kiểm tra nguồn ----------
    src_ocr_images = {s: sorted((src / "ocr" / "images" / s).glob("*.jpg")) for s in SPLITS}
    src_det_images = {s: sorted((src / "detection" / "images" / s).glob("*.jpg")) for s in SPLITS}
    src_ocr_labels = {}
    for s in SPLITS:
        p = src / "ocr" / "labels" / f"{s}.txt"
        lines = [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []
        src_ocr_labels[s] = lines
    if any(not src_ocr_images[s] for s in SPLITS) or any(not src_det_images[s] for s in SPLITS):
        log.error("Thiếu ảnh nguồn trong %s", src)
        return

    new_ocr_ids = ids_from_images(src / "ocr" / "images", r"^xe_(\d+)_p\d+$")
    new_det_ids = ids_from_images(src / "detection" / "images", r"^xe_(\d+)$")
    dst_ocr_ids = ids_from_images(dst_ocr / "images", r"^xe_(\d+)_p\d+$")
    dst_det_ids = ids_from_images(dst_det / "images", r"^xe_(\d+)$")
    overlap_ocr = new_ocr_ids & dst_ocr_ids
    overlap_det = new_det_ids & dst_det_ids
    log.info("Nguồn: OCR crops=%d, det imgs=%d | ID %d..%d",
             sum(len(v) for v in src_ocr_images.values()),
             sum(len(v) for v in src_det_images.values()),
             min(new_det_ids), max(new_det_ids))
    log.info("Đích: OCR crops=%d, det imgs=%d",
             sum(1 for p in (dst_ocr / "images").rglob("*.jpg")),
             sum(1 for p in (dst_det / "images").rglob("*.jpg")))
    if overlap_ocr or overlap_det:
        log.error("TRÙNG ID! OCR=%s DET=%s", sorted(overlap_ocr)[:10], sorted(overlap_det)[:10])
        return

    # ---------- dry-run ----------
    for s in SPLITS:
        log.info("[%s] sẽ thêm OCR %d crop / %d label | det %d ảnh",
                 s, len(src_ocr_images[s]), len(src_ocr_labels[s]), len(src_det_images[s]))
    if not args.apply:
        log.info("DRY-RUN — chưa copy gì. Thêm --apply để merge.")
        return

    # ---------- backup label ----------
    b_ocr = ensure_dir(backup / "ocr_labels")
    b_det = ensure_dir(backup / "detection_labels")
    for s in SPLITS:
        p = dst_ocr / "labels" / f"{s}.txt"
        if p.exists():
            shutil.copy2(p, b_ocr / f"{s}.txt")
        d = dst_det / "labels" / s
        if d.exists():
            shutil.copytree(d, b_det / s, dirs_exist_ok=True)
    log.info("Backup label: %s", backup)

    added_ocr, added_det, added_labels = [], [], []

    # ---------- copy OCR ----------
    for s in SPLITS:
        out_dir = ensure_dir(dst_ocr / "images" / s)
        for p in src_ocr_images[s]:
            dst = out_dir / p.name
            if dst.exists():
                log.error("Đích đã có %s — dừng", dst)
                return
            shutil.copy2(p, dst)
            added_ocr.append(str(dst.relative_to(ROOT)))
        # append label
        label_path = dst_ocr / "labels" / f"{s}.txt"
        old = label_path.read_text(encoding="utf-8").splitlines() if label_path.exists() else []
        lines = src_ocr_labels[s]
        # đảm bảo path đúng format của dataset đích
        fixed = []
        for line in lines:
            rel, text = line.split("\t", 1)
            fname = Path(rel).name
            fixed.append(f"images/{s}/{fname}\t{text}")
        label_path.write_text("\n".join(old + fixed) + "\n", encoding="utf-8")
        added_labels.append(str(label_path.relative_to(ROOT)))
        log.info("[%s] +%d crop, +%d label", s, len(src_ocr_images[s]), len(fixed))

    # ---------- copy detection ----------
    for s in SPLITS:
        out_img = ensure_dir(dst_det / "images" / s)
        out_lbl = ensure_dir(dst_det / "labels" / s)
        for p in src_det_images[s]:
            dst = out_img / p.name
            if dst.exists():
                log.error("Đích đã có %s — dừng", dst)
                return
            shutil.copy2(p, dst)
            added_det.append(str(dst.relative_to(ROOT)))
        src_lbl_dir = src / "detection" / "labels" / s
        n_lbl = 0
        for p in sorted(src_lbl_dir.glob("xe_*.txt")):
            dst = out_lbl / p.name
            if dst.exists():
                log.error("Đích đã có label %s — dừng", dst)
                return
            shutil.copy2(p, dst)
            n_lbl += 1
        log.info("[%s] +%d det ảnh, +%d det label", s, len(src_det_images[s]), n_lbl)

    # ---------- verify count ----------
    report = {
        "timestamp": stamp,
        "source": str(src.relative_to(ROOT)),
        "ocr_added": len(added_ocr),
        "det_added": len(added_det),
        "ocr_labels_appended": added_labels,
        "added_ocr": added_ocr,
        "added_det": added_det,
        "counts": {},
    }
    for s in SPLITS:
        report["counts"][s] = {
            "ocr_crops": len(list((dst_ocr / "images" / s).glob("*.jpg"))),
            "ocr_labels": len([l for l in (dst_ocr / "labels" / f"{s}.txt").read_text(encoding="utf-8").splitlines() if l.strip()]),
            "det_images": len(list((dst_det / "images" / s).glob("*.jpg"))),
            "det_labels": len([p for p in (dst_det / "labels" / s).glob("*.txt") if p.name != "classes.txt"]),
        }
        log.info("[%s] final %s", s, report["counts"][s])
    (work / "merge_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "dataset" / "merge_add_latest.json").write_text(
        json.dumps({"report": str((work / "merge_report.json").relative_to(ROOT)), "timestamp": stamp}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    log.info("XONG merge. Report: %s", work / "merge_report.json")
    log.info("Chưa rebuild group split / chưa retrain.")


if __name__ == "__main__":
    main()
