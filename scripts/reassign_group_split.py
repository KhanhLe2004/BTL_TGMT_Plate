"""Chia lại train/val/test theo group = source + plate text (sau OCR review).

Mục tiêu: không còn source/text xuất hiện ở 2 split.

Chạy dry-run:
    python scripts/reassign_group_split.py

Apply:
    python scripts/reassign_group_split.py --apply

Script sẽ move:
  - detection image + label
  - OCR crop image
  - dòng OCR label/review + crop review
  - manifest split/path
Không sửa nội dung label; giữ nguyên text/status đã review.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.common import ensure_dir  # noqa: E402
from src.utils.logger import get_logger, setup_logger  # noqa: E402

log = get_logger(__name__)
SPLITS = ["train", "val", "test"]


class DSU:
    def __init__(self) -> None:
        self.parent: list[int] = []
        self.size: list[int] = []

    def add(self) -> int:
        i = len(self.parent)
        self.parent.append(i)
        self.size.append(1)
        return i

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict], fields: list[str], sort: bool = True) -> None:
    if sort:
        rows.sort(key=lambda r: (int(r.get("priority") or 3), r.get("rel_path", "")))
    for i, r in enumerate(rows):
        if "idx" in fields:
            r["idx"] = i
        if "page" in fields:
            r["page"] = i // 24
        if "pos_on_page" in fields:
            r["pos_on_page"] = i % 24
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="dataset/data_add_processed")
    ap.add_argument("--review-dir", default="results/review_add")
    ap.add_argument("--crop-review-dir", default="results/review_crop")
    ap.add_argument("--ratios", nargs=3, type=float, default=[0.8, 0.1, 0.1])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    data_dir = ROOT / args.data_dir
    review_dir = ROOT / args.review_dir
    crop_dir = ROOT / args.crop_review_dir
    log_file = data_dir / "reassign_group.log"
    global log
    log = setup_logger("reassign_group_split", log_file=log_file)

    man = read_csv(data_dir / "manifest.csv")
    man_fields = list(man[0].keys())
    manmap = {r["name"]: r for r in man}

    labels_by_name: dict[str, list[tuple[str, str]]] = defaultdict(list)  # name -> (rel, text)
    for split in SPLITS:
        p = data_dir / "ocr" / "labels" / f"{split}.txt"
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rel, text = line.split("\t", 1)
            rel = rel.strip()
            name = Path(rel).name.rsplit("_p", 1)[0]
            labels_by_name[name].append((rel, text.strip()))

    review_rows = {}
    review_fields = None
    for split in SPLITS:
        p = review_dir / f"ocr_review_{split}.csv"
        rows = read_csv(p)
        if rows and review_fields is None:
            review_fields = list(rows[0].keys())
        for r in rows:
            review_rows[r["rel_path"]] = r

    crop_rows = {}
    crop_fields = None
    for split in SPLITS:
        p = crop_dir / f"crop_review_{split}.csv"
        rows = read_csv(p)
        if rows and crop_fields is None:
            crop_fields = list(rows[0].keys())
        for r in rows:
            crop_rows[r["rel_path"]] = r

    # group theo source + text
    dsu = DSU()
    node: dict[tuple[str, str], int] = {}

    def get(kind: str, value: str) -> int:
        key = (kind, value)
        if key not in node:
            node[key] = dsu.add()
        return node[key]

    for r in man:
        src = r["source"]
        dsu.union(get("S", src), get("I", r["name"]))
        for _, text in labels_by_name.get(r["name"], []):
            if text:
                dsu.union(get("S", src), get("T", text))

    groups: dict[int, list[str]] = defaultdict(list)
    for r in man:
        groups[dsu.find(get("I", r["name"]))].append(r["name"])

    rng = random.Random(args.seed)
    group_list = list(groups.values())
    rng.shuffle(group_list)
    group_list.sort(key=lambda names: len(names), reverse=True)

    total = len(man)
    targets = {
        "train": int(total * args.ratios[0]),
        "val": int(total * args.ratios[1]),
        "test": total - int(total * args.ratios[0]) - int(total * args.ratios[1]),
    }
    counts = {s: 0 for s in SPLITS}
    new_split: dict[str, str] = {}
    for names in group_list:
        split = max(SPLITS, key=lambda s: (targets[s] - counts[s], s == "train"))
        if counts[split] >= targets[split]:
            split = min(SPLITS, key=lambda s: counts[s])
        for n in names:
            new_split[n] = split
        counts[split] += len(names)

    moves = [(r["name"], r["split"], new_split[r["name"]]) for r in man if r["split"] != new_split[r["name"]]]
    new_counts = Counter(new_split[n] for n in manmap)
    new_crop_counts = Counter()
    for n in manmap:
        new_crop_counts[new_split[n]] += len(labels_by_name.get(n, []))

    # overlap check on new assignment
    text_sets = {s: set() for s in SPLITS}
    src_sets = {s: set() for s in SPLITS}
    for n, rec in manmap.items():
        s = new_split[n]
        src_sets[s].add(rec["source"])
        for _, text in labels_by_name.get(n, []):
            if text:
                text_sets[s].add(text)
    overlap_text = {
        "train_val": len(text_sets["train"] & text_sets["val"]),
        "train_test": len(text_sets["train"] & text_sets["test"]),
        "val_test": len(text_sets["val"] & text_sets["test"]),
    }
    overlap_source = {
        "train_val": len(src_sets["train"] & src_sets["val"]),
        "train_test": len(src_sets["train"] & src_sets["test"]),
        "val_test": len(src_sets["val"] & src_sets["test"]),
    }
    log.info("Groups: %d | total imgs=%d | targets=%s | new_counts=%s",
             len(group_list), total, targets, dict(new_counts))
    log.info("New crop counts: %s", dict(new_crop_counts))
    log.info("Moves: %d ảnh", len(moves))
    for n, old, new in moves[:20]:
        log.info("  %s: %s -> %s", n, old, new)
    log.info("Overlap text: %s", overlap_text)
    log.info("Overlap source: %s", overlap_source)

    if not args.apply:
        log.info("DRY-RUN — chưa ghi gì. Thêm --apply để thực hiện.")
        return

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    label_backup = ensure_dir(data_dir / "ocr" / "labels" / "backup")
    review_backup = ensure_dir(review_dir / "backup_group")
    crop_backup = ensure_dir(review_dir / "backup_group_crop")
    for split in SPLITS:
        p = data_dir / "ocr" / "labels" / f"{split}.txt"
        shutil.copy2(p, label_backup / f"{split}_before_group_{stamp}.txt")
        rp = review_dir / f"ocr_review_{split}.csv"
        if rp.exists():
            shutil.copy2(rp, review_backup / f"{split}_before_group_{stamp}.csv")
        cp = crop_dir / f"crop_review_{split}.csv"
        if cp.exists():
            shutil.copy2(cp, crop_backup / f"{split}_before_group_{stamp}.csv")

    # move detection + OCR files
    for n, old, new in moves:
        rec = manmap[n]
        for src, dst in [
            (data_dir / "detection" / "images" / old / f"{n}.jpg",
             data_dir / "detection" / "images" / new / f"{n}.jpg"),
            (data_dir / "detection" / "labels" / old / f"{n}.txt",
             data_dir / "detection" / "labels" / new / f"{n}.txt"),
        ]:
            if src.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    dst.unlink()
                shutil.move(str(src), str(dst))
        for p in (data_dir / "ocr" / "images" / old).glob(f"{n}_p*.jpg"):
            dst = data_dir / "ocr" / "images" / new / p.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                dst.unlink()
            shutil.move(str(p), str(dst))
        rec["split"] = new
        rec["image"] = str((data_dir / "detection" / "images" / new / f"{n}.jpg").relative_to(ROOT))
        rec["det_label"] = str((data_dir / "detection" / "labels" / new / f"{n}.txt").relative_to(ROOT))

    # labels
    label_lines = {s: [] for s in SPLITS}
    for n in manmap:
        s = new_split[n]
        for rel, text in labels_by_name.get(n, []):
            fname = Path(rel).name
            new_rel = f"images/{s}/{fname}"
            label_lines[s].append(f"{new_rel}\t{text}")
        rec = manmap[n]
        rec["crops"] = ";".join(f"images/{s}/{Path(rel).name}" for rel, _ in labels_by_name.get(n, []))
        rec["targets"] = ";".join(text for _, text in labels_by_name.get(n, []) if text)
    for s in SPLITS:
        (data_dir / "ocr" / "labels" / f"{s}.txt").write_text(
            "\n".join(label_lines[s]) + ("\n" if label_lines[s] else ""), encoding="utf-8")

    # OCR review rows
    if review_fields:
        per_split = {s: [] for s in SPLITS}
        for rel, r in review_rows.items():
            n = Path(rel).name.rsplit("_p", 1)[0]
            s = new_split[n]
            fname = Path(rel).name
            new_rel = f"images/{s}/{fname}"
            r["split"] = s
            r["rel_path"] = new_rel
            r["image"] = str((data_dir / "ocr" / "images" / s / fname).relative_to(ROOT))
            per_split[s].append(r)
        for s in SPLITS:
            write_rows(review_dir / f"ocr_review_{s}.csv", per_split[s], review_fields)

    # crop review rows
    if crop_fields:
        per_split = {s: [] for s in SPLITS}
        for rel, r in crop_rows.items():
            if rel not in review_rows:
                continue
            n = Path(rel).name.rsplit("_p", 1)[0]
            s = new_split[n]
            fname = Path(rel).name
            new_rel = f"images/{s}/{fname}"
            r["split"] = s
            r["rel_path"] = new_rel
            r["image"] = str((data_dir / "ocr" / "images" / s / fname).relative_to(ROOT))
            per_split[s].append(r)
        for s in SPLITS:
            write_rows(crop_dir / f"crop_review_{s}.csv", per_split[s], crop_fields)

    # manifest
    with open(data_dir / "manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=man_fields)
        w.writeheader()
        w.writerows(man)

    # report
    report_path = data_dir / "split_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    for s in SPLITS:
        recs = [r for r in man if r["split"] == s]
        report["counts"][s] = {
            "images": len(recs),
            "crops": sum(int(r["n_crops"]) for r in recs),
        }
        rows = read_csv(review_dir / f"ocr_review_{s}.csv")
        report["priority"][s] = dict(Counter(int(r["priority"]) for r in rows))
        flags = Counter()
        for r in rows:
            for x in (r.get("flags") or "").split(";"):
                if x:
                    flags[x] += 1
        report["flags"][s] = dict(flags)
    report["crop_total"] = sum(int(r["n_crops"]) for r in man)
    report["no_plate_images"] = sum(1 for r in man if int(r["n_crops"]) == 0)
    report["group_reassign"] = {
        "seed": args.seed,
        "ratios": args.ratios,
        "moves": len(moves),
        "overlap_text": overlap_text,
        "overlap_source": overlap_source,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (data_dir / "group_reassign_report.json").write_text(
        json.dumps({"moves": [{"name": n, "old": o, "new": w} for n, o, w in moves],
                    "counts": dict(new_counts)}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    log.info("XONG: move %d ảnh | counts=%s", len(moves), dict(new_counts))


if __name__ == "__main__":
    main()
