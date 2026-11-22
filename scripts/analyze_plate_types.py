"""Thống kê loại xe cuối cùng — dùng hình dạng TỪ BBOX DETECTION GỐC (chính xác nhất)."""
import sys
import re
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.ocr_labels import read_ocr_labels
from src.ocr.postprocess import parse_plate, shape_from_ratio

DET_LABELS = Path("dataset/detection_dataset/labels")


def load_bbox_shapes() -> dict[str, str]:
    shapes: dict[str, str] = {}
    for lbl in list(DET_LABELS.glob("train/*.txt")) + list(DET_LABELS.glob("val/*.txt")) + list(DET_LABELS.glob("test/*.txt")):
        if lbl.name == "classes.txt":
            continue
        with open(lbl, encoding="utf-8") as f:
            lines = [l for l in f if l.strip()]
        for i, line in enumerate(lines):
            parts = line.split()
            if len(parts) >= 5:
                w, h = float(parts[3]), float(parts[4])
                shapes[f"{lbl.stem}_p{i}.jpg"] = shape_from_ratio(w / max(h, 1e-9))
    return shapes


def main() -> None:
    labels = []
    for split in ["train", "val", "test"]:
        labels += read_ocr_labels(f"dataset/ocr_dataset/labels/{split}.txt")

    shapes = load_bbox_shapes()
    types = Counter()
    shape_counter = Counter()
    bad = []
    for p, t in labels:
        shape = shapes.get(p.name)  # None nếu không map được (fallback mặc định)
        info = parse_plate(t, plate_shape=shape)
        if info.is_valid:
            types[info.plate_type] += 1
            shape_counter[shape or "unknown_shape"] += 1
        else:
            bad.append(t)

    total = len(labels)
    print(f"Tong: {total} | Hop le: {sum(types.values())} ({100 * sum(types.values()) / total:.2f}%)")
    print("Phan bo loai xe (hinh dang tu bbox detection goc):")
    for k, v in sorted(types.items(), key=lambda x: -x[1]):
        print(f"  {k:>12}: {v:>5} ({100 * v / total:.1f}%)")
    print(f"Khong hop le: {len(bad)}")
    print("Shape sach:", dict(shape_counter))


if __name__ == "__main__":
    main()
