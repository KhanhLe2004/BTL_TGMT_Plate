"""Apply corrections từ CSV review OCR (KEEP/CORRECT/REJECT/UNSURE).

Chạy dry-run trước:
    python scripts/apply_ocr_corrections.py \
        --csv results/review/ocr_review_test.csv

Apply thật:
    python scripts/apply_ocr_corrections.py \
        --csv results/review/ocr_review_test.csv --apply

Quy ước:
  - status rỗng / KEEP : giữ nguyên
  - UNSURE : giữ nguyên (mặc định) hoặc loại khỏi label nếu --drop-unsure
  - CORRECT : dùng corrected_text (sẽ normalize_raw)
  - REJECT  : xoá khỏi label + chuyển ảnh sang skipped/review_rejected/<split>/

Với dataset pseudo-label (data_add_processed), nên dùng:
  --require-reviewed  chặn apply nếu còn dòng status rỗng
  --drop-unsure       loại UNSURE khỏi label + move sang skipped/review_unsure/<split>/

Luôn backup label trước khi ghi (trừ dry-run).
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ocr.postprocess import normalize_raw  # noqa: E402
from src.utils.common import ensure_dir, load_yaml  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

log = get_logger(__name__)
CHARSET = set(load_yaml(ROOT / "configs" / "ocr" / "vietocr.yaml").get(
    "vocab", "0123456789ABCDEFGHKLMNPRSTUVXYZĐ"
))
STATUSES = {"", "KEEP", "CORRECT", "REJECT", "UNSURE"}


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def validate_text(text: str) -> tuple[str, list[str]]:
    norm = normalize_raw(text)
    warnings: list[str] = []
    if not norm:
        warnings.append("empty")
    bad = sorted(set(norm) - CHARSET)
    if bad:
        warnings.append(f"invalid_charset={bad}")
    if len(norm) < 5 or len(norm) > 10:
        warnings.append(f"length={len(norm)}")
    return norm, warnings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--labels-dir", default="dataset/ocr_dataset/labels")
    parser.add_argument("--reject-dir", default="dataset/ocr_dataset/skipped/review_rejected")
    parser.add_argument(
        "--unsure-dir",
        default="dataset/ocr_dataset/skipped/review_unsure",
        help="nơi move ảnh UNSURE khi dùng --drop-unsure",
    )
    parser.add_argument(
        "--drop-unsure",
        action="store_true",
        help="loại dòng UNSURE khỏi label + move ảnh (dùng cho dataset pseudo-label)",
    )
    parser.add_argument(
        "--require-reviewed",
        action="store_true",
        help="abort nếu còn dòng status rỗng (chưa review)",
    )
    parser.add_argument("--apply", action="store_true", help="ghi thay đổi (mặc định dry-run)")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.is_absolute():
        csv_path = ROOT / csv_path
    rows = read_csv(csv_path)
    if not rows:
        log.error("CSV rỗng: %s", csv_path)
        return

    status_counts = Counter()
    changes: dict[str, tuple[str, str]] = {}  # rel -> (old, new)
    rejects: set[str] = set()
    unsures: set[str] = set()
    unreviewed: list[str] = []
    warnings: list[str] = []

    for r in rows:
        status = (r.get("status") or "").strip().upper()
        if status not in STATUSES:
            log.error("Status không hợp lệ: %r (rel=%s)", r.get("status"), r.get("rel_path"))
            return
        status_counts[status or "(blank)"] += 1
        if not status:
            unreviewed.append(r["rel_path"])
        if status == "UNSURE":
            unsures.add(r["rel_path"])
        if status != "CORRECT":
            if status == "REJECT":
                rejects.add(r["rel_path"])
            continue
        old = r.get("target", "")
        new_raw = r.get("corrected_text", "")
        norm, warns = validate_text(new_raw)
        if warns:
            warnings.append(f"{r['rel_path']}: {warns} (raw={new_raw!r}, norm={norm!r})")
        if not norm:
            warnings.append(f"{r['rel_path']}: CORRECT nhưng corrected_text rỗng")
            continue
        if norm != old:
            changes[r["rel_path"]] = (old, norm)

    splits = sorted({(r.get("split") or "").strip() for r in rows if r.get("split")})
    drop_unsure = args.drop_unsure
    n_drop_unsure = len(unsures) if drop_unsure else 0
    bad_keep = [
        r["rel_path"]
        for r in rows
        if (r.get("status") or "").strip().upper() == "KEEP"
        and not (r.get("target") or "").strip()
    ]
    log.info("CSV: %s | rows=%d | status=%s", csv_path.name, len(rows), dict(status_counts))
    log.info(
        "Splits: %s | CORRECT changes=%d | REJECT=%d | UNSURE(drop)=%d | blank=%d",
        splits, len(changes), len(rejects), n_drop_unsure, len(unreviewed),
    )
    if args.require_reviewed and unreviewed:
        log.error(
            "Còn %d dòng chưa review (status rỗng) — vd: %s",
            len(unreviewed), unreviewed[:10],
        )
        log.error("Review hết rồi chạy lại, hoặc bỏ --require-reviewed nếu chấp nhận giữ pseudo-label.")
        return
    if args.require_reviewed and bad_keep:
        log.error(
            "Có %d dòng KEEP nhưng target rỗng — vd: %s. "
            "Đổi sang REJECT/UNSURE hoặc nhập CORRECT.",
            len(bad_keep), bad_keep[:10],
        )
        return
    for w in warnings[:50]:
        log.warning("  %s", w)
    if len(warnings) > 50:
        log.warning("  ... %d warnings nữa", len(warnings) - 50)
    if not changes and not rejects and not drop_unsure:
        log.info("Không có thay đổi.")
        return

    if not args.apply:
        log.info("DRY-RUN — chưa ghi gì. Thêm --apply để thực hiện.")
        for rel, (old, new) in list(changes.items())[:20]:
            log.info("  CORRECT %s: %s -> %s", rel, old, new)
        return

    labels_dir = ensure_dir(ROOT / args.labels_dir)
    backup_dir = ensure_dir(labels_dir / "backup")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for split in splits:
        label_file = labels_dir / f"{split}.txt"
        if not label_file.exists():
            log.warning("Không thấy label file %s — bỏ qua", label_file)
            continue
        lines = label_file.read_text(encoding="utf-8").splitlines()
        out_lines: list[str] = []
        n_corr = n_rej = n_unsure = 0
        seen = set()
        for line in lines:
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                out_lines.append(line)
                continue
            rel, text = parts[0].strip(), parts[1].strip()
            seen.add(rel)
            if rel in rejects:
                n_rej += 1
                continue
            if drop_unsure and rel in unsures:
                n_unsure += 1
                continue
            if rel in changes:
                old, new = changes[rel]
                out_lines.append(f"{rel}\t{new}")
                n_corr += 1
            else:
                out_lines.append(line)

        # CORRECT/REJECT/UNSURE rows không có trong label file
        for rel in set(changes) | rejects | (unsures if drop_unsure else set()):
            if rel not in seen:
                log.warning("  %s không có trong %s", rel, label_file.name)

        backup = backup_dir / f"{split}_{stamp}.txt"
        shutil.copy2(label_file, backup)
        label_file.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        log.info(
            "[%s] backup=%s | correct=%d | reject=%d | unsure=%d | còn=%d dòng",
            split, backup.name, n_corr, n_rej, n_unsure, len(out_lines),
        )

    def move_by_status(status: str, dest_root: Path) -> None:
        for split in splits:
            sdir = ensure_dir(dest_root / split)
            for r in rows:
                if (r.get("status") or "").strip().upper() != status:
                    continue
                img = Path(r.get("image", ""))
                if not img.is_absolute():
                    img = ROOT / img
                if not img.exists():
                    log.warning("%s: không thấy ảnh %s", status, img)
                    continue
                dest = sdir / img.name
                if dest.exists():
                    dest = sdir / f"{img.stem}_{stamp}{img.suffix}"
                shutil.move(str(img), str(dest))
                log.info("  moved %s -> %s", img, dest)

    # Move rejected images
    reject_root = ensure_dir(ROOT / args.reject_dir)
    move_by_status("REJECT", reject_root)
    unsure_root = None
    if drop_unsure:
        unsure_root = ensure_dir(ROOT / args.unsure_dir)
        move_by_status("UNSURE", unsure_root)

    log.info("Xong. Nếu sai, khôi phục label từ %s và ảnh từ %s.",
             backup_dir, reject_root)
    if unsure_root is not None:
        log.info("Ảnh UNSURE đã move sang %s", unsure_root)


if __name__ == "__main__":
    main()
