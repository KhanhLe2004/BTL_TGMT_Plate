"""Apply review CSV của data_add_processed cho cả 3 split.

Mặc định dry-run. Dùng --apply để ghi thật.

Ví dụ:
    python scripts/apply_review_add.py
    python scripts/apply_review_add.py --apply

Mặc định:
  - bắt buộc review hết (--require-reviewed): còn status rỗng thì abort;
  - loại UNSURE khỏi label + move ảnh sang skipped/review_unsure/<split>/;
  - REJECT move sang skipped/review_rejected/<split>/;
  - backup label cũ vào labels/backup/.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("test", "val", "train")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--review-dir", default="results/review_add")
    ap.add_argument("--data-dir", default="dataset/data_add_processed")
    ap.add_argument("--apply", action="store_true", help="ghi thay đổi (mặc định dry-run)")
    ap.add_argument(
        "--allow-unreviewed",
        action="store_true",
        help="cho phép giữ các dòng chưa review (mặc định abort)",
    )
    ap.add_argument(
        "--keep-unsure",
        action="store_true",
        help="giữ UNSURE trong label (mặc định loại bỏ)",
    )
    args = ap.parse_args()

    review_dir = ROOT / args.review_dir
    data_dir = ROOT / args.data_dir
    labels_dir = data_dir / "ocr" / "labels"
    csvs = {s: review_dir / f"ocr_review_{s}.csv" for s in SPLITS}

    missing = [str(p) for p in csvs.values() if not p.exists()]
    if missing:
        print("Thiếu CSV review:")
        for p in missing:
            print("  ", p)
        sys.exit(1)
    if not labels_dir.exists():
        print(f"Thiếu labels dir: {labels_dir}")
        sys.exit(1)

    for split in SPLITS:
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "apply_ocr_corrections.py"),
            "--csv", str(csvs[split]),
            "--labels-dir", str(labels_dir),
            "--reject-dir", str(data_dir / "ocr" / "skipped" / "review_rejected"),
            "--unsure-dir", str(data_dir / "ocr" / "skipped" / "review_unsure"),
        ]
        if not args.allow_unreviewed:
            cmd.append("--require-reviewed")
        if not args.keep_unsure:
            cmd.append("--drop-unsure")
        if args.apply:
            cmd.append("--apply")
        print(f"\n=== {split} ===")
        code = subprocess.call(cmd, cwd=ROOT)
        if code != 0:
            print(f"Apply lỗi ở split {split} (exit={code})")
            sys.exit(code)


if __name__ == "__main__":
    main()
