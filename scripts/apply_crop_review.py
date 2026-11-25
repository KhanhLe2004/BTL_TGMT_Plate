"""Apply kết quả review crop (GOOD/BAD/UNSURE) trước khi review OCR.

Chạy dry-run:
    python scripts/apply_crop_review.py

Apply thật:
    python scripts/apply_crop_review.py --apply

Mặc định yêu cầu review hết (không còn crop_status rỗng).
- GOOD  : giữ nguyên trong OCR dataset
- BAD   : xoá khỏi OCR label + review CSV, move ảnh sang skipped/crop_rejected/<split>/
- UNSURE: xoá khỏi OCR label + review CSV, move ảnh sang skipped/crop_unsure/<split>/

Không sửa detection labels/boxes.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.common import ensure_dir  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

log = get_logger(__name__)
SPLITS = ("train", "val", "test")
STATUSES = {"", "GOOD", "BAD", "UNSURE"}


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_review(path: Path, rows: list[dict], fields: list[str]) -> None:
    rows.sort(key=lambda r: (int(r.get("priority") or 3), r.get("rel_path", "")))
    for i, r in enumerate(rows):
        r["idx"] = i
        r["page"] = i // 24
        r["pos_on_page"] = i % 24
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crop-review-dir", default="results/review_crop")
    ap.add_argument("--data-dir", default="dataset/data_add_processed")
    ap.add_argument("--review-dir", default="results/review_add")
    ap.add_argument("--apply", action="store_true", help="ghi thay đổi (mặc định dry-run)")
    ap.add_argument("--allow-unreviewed", action="store_true", help="cho phép còn crop chưa review")
    args = ap.parse_args()

    crop_dir = ROOT / args.crop_review_dir
    data_dir = ROOT / args.data_dir
    review_dir = ROOT / args.review_dir

    crop_rows: dict[str, list[dict]] = {}
    for split in SPLITS:
        p = crop_dir / f"crop_review_{split}.csv"
        if not p.exists():
            log.error("Thiếu %s — chạy scripts/build_crop_review.py", p)
            return
        crop_rows[split] = read_csv(p)

    status_counts = Counter()
    drop: dict[str, dict[str, str]] = {s: {} for s in SPLITS}  # split -> rel -> status
    blanks = 0
    for split, rows in crop_rows.items():
        for r in rows:
            st = (r.get("crop_status") or "").strip().upper()
            if st not in STATUSES:
                log.error("crop_status không hợp lệ: %r (%s)", r.get("crop_status"), r.get("rel_path"))
                return
            status_counts[st or "blank"] += 1
            if not st:
                blanks += 1
            elif st in ("BAD", "UNSURE"):
                drop[split][r["rel_path"]] = st

    log.info("Crop review: %s | BAD=%d UNSURE=%d | blank=%d",
             dict(status_counts),
             sum(1 for s in drop.values() for v in s.values() if v == "BAD"),
             sum(1 for s in drop.values() for v in s.values() if v == "UNSURE"),
             blanks)
    if blanks and not args.allow_unreviewed:
        log.error("Còn %d crop chưa review. Review hết hoặc dùng --allow-unreviewed.", blanks)
        return
    if not args.apply:
        log.info("DRY-RUN — chưa ghi gì. Thêm --apply để thực hiện.")
        for split, items in drop.items():
            for rel, st in list(items.items())[:10]:
                log.info("  %s %s: %s", split, st, rel)
        if sum(len(x) for x in drop.values()) == 0:
            log.info("Không có crop BAD/UNSURE.")
        return

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    label_backup = ensure_dir(data_dir / "ocr" / "labels" / "backup")
    review_backup = ensure_dir(review_dir / "backup_crop_review")
    dropped_rows: list[dict] = []

    for split in SPLITS:
        label_file = data_dir / "ocr" / "labels" / f"{split}.txt"
        review_file = review_dir / f"ocr_review_{split}.csv"
        if not label_file.exists() or not review_file.exists():
            log.warning("Thiếu %s hoặc %s — bỏ qua", label_file, review_file)
            continue

        shutil.copy2(label_file, label_backup / f"{split}_before_crop_{stamp}.txt")
        shutil.copy2(review_file, review_backup / f"{split}_before_crop_{stamp}.csv")

        drop_rel = drop[split]
        lines = label_file.read_text(encoding="utf-8").splitlines()
        keep_lines = []
        removed = 0
        for line in lines:
            if not line.strip():
                continue
            rel = line.split("\t", 1)[0].strip()
            if rel in drop_rel:
                removed += 1
                continue
            keep_lines.append(line)
        label_file.write_text("\n".join(keep_lines) + ("\n" if keep_lines else ""), encoding="utf-8")

        rows = read_csv(review_file)
        fields = list(rows[0].keys()) if rows else []
        keep_rows = []
        removed_rows = 0
        for r in rows:
            if r["rel_path"] in drop_rel:
                removed_rows += 1
                dropped_rows.append({
                    "split": split, "rel_path": r["rel_path"],
                    "crop_status": drop_rel[r["rel_path"]],
                    "ocr_status": r.get("status", ""), "target": r.get("target", ""),
                })
                continue
            keep_rows.append(r)
        if fields:
            write_review(review_file, keep_rows, fields)
        log.info("[%s] label -%d dòng | review -%d dòng | còn %d",
                 split, removed, removed_rows, len(keep_rows))

    # move crops
    for split in SPLITS:
        for rel, st in drop[split].items():
            src = data_dir / "ocr" / rel
            if not src.exists():
                log.warning("Không thấy crop %s", src)
                continue
            dest_dir = ensure_dir(
                data_dir / "ocr" / "skipped"
                / ("crop_rejected" if st == "BAD" else "crop_unsure") / split)
            dest = dest_dir / src.name
            if dest.exists():
                dest = dest_dir / f"{src.stem}_{stamp}{src.suffix}"
            shutil.move(str(src), str(dest))

    # manifest: recompute crops/targets per image from labels
    man_path = data_dir / "manifest.csv"
    man = read_csv(man_path)
    man_fields = list(man[0].keys()) if man else []
    by_name: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for split in SPLITS:
        p = data_dir / "ocr" / "labels" / f"{split}.txt"
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rel, t = line.split("\t", 1)
            name = Path(rel.strip()).name.rsplit("_p", 1)[0]
            by_name[name].append((rel.strip(), t.strip()))
    no_crop_rows = []
    for r in man:
        rels = by_name.get(r["name"], [])
        r["n_crops"] = str(len(rels))
        r["crops"] = ";".join(x[0] for x in rels)
        r["targets"] = ";".join(x[1] for x in rels)
        if not rels:
            no_crop_rows.append(r)
    with open(man_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=man_fields)
        w.writeheader()
        w.writerows(man)
    if no_crop_rows:
        with open(data_dir / "ocr_no_crop_after_crop_review.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["name", "split", "source", "image", "n_boxes"])
            w.writeheader()
            for r in no_crop_rows:
                w.writerow({k: r.get(k, "") for k in ["name", "split", "source", "image", "n_boxes"]})

    # report
    report_path = data_dir / "split_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    for split in SPLITS:
        recs = [r for r in man if r["split"] == split]
        report["counts"][split] = {
            "images": len(recs),
            "crops": sum(int(r["n_crops"]) for r in recs),
        }
        rows = read_csv(review_dir / f"ocr_review_{split}.csv")
        report["priority"][split] = dict(Counter(int(r["priority"]) for r in rows))
        flags = Counter()
        for r in rows:
            for x in (r.get("flags") or "").split(";"):
                if x:
                    flags[x] += 1
        report["flags"][split] = dict(flags)
    report["crop_total"] = sum(int(r["n_crops"]) for r in man)
    report["no_plate_images"] = sum(1 for r in man if int(r["n_crops"]) == 0)
    report["crop_review"] = {
        "status": dict(status_counts),
        "dropped_bad": sum(1 for s in drop.values() for v in s.values() if v == "BAD"),
        "dropped_unsure": sum(1 for s in drop.values() for v in s.values() if v == "UNSURE"),
        "images_without_ocr_crops": len(no_crop_rows),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (data_dir / "crop_review_apply_report.json").write_text(
        json.dumps({"dropped": dropped_rows, "images_without_ocr_crops":
                    [r["name"] for r in no_crop_rows]}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    log.info("XONG: bỏ %d crop | ảnh không còn crop OCR: %d", len(dropped_rows), len(no_crop_rows))
    log.info("Backup label: %s | review: %s", label_backup, review_backup)


if __name__ == "__main__":
    main()
