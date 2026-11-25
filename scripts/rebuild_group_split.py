"""Tạo group split OCR: không source image và không plate text xuất hiện ở 2 split.

Group = connected components của (source image) và (plate text):
  - cùng source  -> cùng group
  - cùng text    -> cùng group

Chạy:
    python scripts/rebuild_group_split.py --out dataset/ocr_dataset/labels_group

Lưu ý:
  - KHÔNG sửa labels hiện tại; chỉ ghi labels_group/.
  - Dùng cho lần RETRAIN tiếp theo. Không dùng group test mới để đánh giá
    checkpoint hiện tại vì checkpoint đã train trên split cũ (có thể đã thấy
    ảnh/text trong group test mới).
  - Đánh giá trung thực cho model hiện tại: dùng clean-text subset của test cũ.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.common import ensure_dir  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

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


def read_rows(labels_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for split in SPLITS:
        path = labels_dir / f"{split}.txt"
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\r\n")
                if not line.strip():
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                rows.append({"split": split, "rel_path": parts[0].strip(), "text": parts[1].strip()})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels-dir", default="dataset/ocr_dataset/labels")
    parser.add_argument("--out", default="dataset/ocr_dataset/labels_group")
    parser.add_argument("--manifest", default="", help="manifest.csv để lấy source thật (video/session)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ratios", nargs=3, type=float, default=[0.70, 0.15, 0.15])
    parser.add_argument("--no-write", action="store_true", help="chỉ in thống kê")
    args = parser.parse_args()

    labels_dir = ROOT / args.labels_dir
    rows = read_rows(labels_dir)
    if not rows:
        log.error("Không có label trong %s", labels_dir)
        return
    log.info("Tổng mẫu: %d", len(rows))

    source_map: dict[str, str] = {}
    if args.manifest:
        mp = ROOT / args.manifest
        if mp.exists():
            with open(mp, encoding="utf-8-sig", newline="") as f:
                for rec in csv.DictReader(f):
                    source_map[rec["name"]] = rec.get("source") or rec["name"]
            log.info("Manifest source: %d ảnh", len(source_map))
        else:
            log.warning("Không thấy manifest %s — dùng tên ảnh", mp)

    dsu = DSU()
    node_ids: dict[tuple[str, str], int] = {}

    def node(kind: str, value: str) -> int:
        key = (kind, value)
        if key not in node_ids:
            node_ids[key] = dsu.add()
        return node_ids[key]

    for r in rows:
        stem = Path(r["rel_path"]).stem
        m = __import__("re").match(r"^(.*?)_p\d+$", stem)
        name = m.group(1) if m else stem
        source = source_map.get(name, name)
        r["source"] = source
        dsu.union(node("S", source), node("T", r["text"]))

    groups: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        groups[dsu.find(node("T", r["text"]))].append(r)

    rng = random.Random(args.seed)
    group_list = list(groups.items())
    rng.shuffle(group_list)
    group_list.sort(key=lambda kv: len(kv[1]), reverse=True)

    total = len(rows)
    ratios = args.ratios
    targets = {
        "train": int(total * ratios[0]),
        "val": int(total * ratios[1]),
        "test": total - int(total * ratios[0]) - int(total * ratios[1]),
    }
    counts = {s: 0 for s in SPLITS}
    assigned: dict[str, list[dict]] = {s: [] for s in SPLITS}
    for _, grows in group_list:
        # split còn thiếu nhiều nhất so với target (ưu tiên train khi hòa)
        split = max(SPLITS, key=lambda s: (targets[s] - counts[s], s == "train"))
        if counts[split] >= targets[split]:
            split = min(SPLITS, key=lambda s: counts[s])
        assigned[split].extend(grows)
        counts[split] += len(grows)

    report = {
        "seed": args.seed,
        "ratios": ratios,
        "total": total,
        "n_groups": len(groups),
        "manifest": args.manifest or None,
        "counts": {s: len(assigned[s]) for s in SPLITS},
        "targets": targets,
        "length_hist": {s: dict(Counter(len(r["text"]) for r in assigned[s])) for s in SPLITS},
        "unique_texts": {s: len({r["text"] for r in assigned[s]}) for s in SPLITS},
        "unique_sources": {s: len({r["source"] for r in assigned[s]}) for s in SPLITS},
    }

    # kiểm tra overlap
    text_sets = {s: {r["text"] for r in assigned[s]} for s in SPLITS}
    src_sets = {s: {r["source"] for r in assigned[s]} for s in SPLITS}
    report["overlap_text"] = {
        "train_val": len(text_sets["train"] & text_sets["val"]),
        "train_test": len(text_sets["train"] & text_sets["test"]),
        "val_test": len(text_sets["val"] & text_sets["test"]),
    }
    report["overlap_source"] = {
        "train_val": len(src_sets["train"] & src_sets["val"]),
        "train_test": len(src_sets["train"] & src_sets["test"]),
        "val_test": len(src_sets["val"] & src_sets["test"]),
    }

    log.info("Groups: %d | counts=%s | targets=%s", len(groups), report["counts"], targets)
    log.info("Overlap text: %s", report["overlap_text"])
    log.info("Overlap source: %s", report["overlap_source"])

    if args.no_write:
        return

    out_dir = ensure_dir(ROOT / args.out)
    for split in SPLITS:
        rows_s = sorted(assigned[split], key=lambda r: r["rel_path"])
        with open(out_dir / f"{split}.txt", "w", encoding="utf-8") as f:
            for r in rows_s:
                f.write(f"{r['rel_path']}\t{r['text']}\n")
        log.info("[%s] %d mẫu → %s", split, len(rows_s), out_dir / f"{split}.txt")

    (out_dir / "group_split_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log.info("→ %s", out_dir / "group_split_report.json")
    log.warning(
        "Dùng split này cho lần RETRAIN tiếp theo. Không dùng để đánh giá "
        "checkpoint hiện tại (đã train trên split cũ)."
    )


if __name__ == "__main__":
    main()
