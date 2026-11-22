"""Kiểm chứng heuristic ĐẾM KÝ TỰ DÒNG TRÊN trên dataset.

Kỳ vọng:
  - Biển 2 dòng ô tô (tall, len-8) : dòng trên ~3 ký tự ("29A")
  - Xe máy 4 số cũ (square, len-8): dòng trên ~4 ký tự ("66-N2")
  - Xe máy 5 số (len-9)           : dòng trên ~4 ký tự ("29N1")
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collections import Counter

from src.data.ocr_labels import read_ocr_labels
from src.ocr.preprocess import count_row_chars, load_bbox_shape_map
from src.utils.common import imread_unicode


def main() -> None:
    labels = []
    for split in ["train", "val", "test"]:
        labels += read_ocr_labels(f"dataset/ocr_dataset/labels/{split}.txt")
    shapes = load_bbox_shape_map("dataset/detection_dataset/labels")

    stats = {"tall_8": Counter(), "square_8": Counter(), "len9": Counter()}
    for p, t in labels:
        shape = shapes.get(p.name)
        if not shape:
            continue
        if len(t) == 8 and shape == "tall":
            key = "tall_8"
        elif len(t) == 8 and shape == "square":
            key = "square_8"
        elif len(t) == 9:
            key = "len9"
        else:
            continue
        img = imread_unicode(p)
        top, bottom = count_row_chars(img)
        stats[key][top] += 1

    print("Phân bố số ký tự DÒNG TRÊN (top) theo nhóm:")
    for key, c in stats.items():
        total = sum(c.values())
        print(f"  {key} (n={total}): " + ", ".join(f"top={k}: {v} ({100*v/total:.0f}%)" for k, v in sorted(c.items())))

    # Độ chính xác nếu dùng rule: top <= 3 → ô tô, top >= 4 → xe máy
    # tall_8 thực tế là ô tô; square_8 + len9 thực tế là xe máy (phần lớn)
    print("\nĐánh giá rule 'top<=3 → o_to, top>=4 → xe_may':")
    for key, expected in [("tall_8", "o_to"), ("square_8", "xe_may"), ("len9", "xe_may")]:
        c = stats[key]
        correct = sum(v for k, v in c.items() if (k <= 3) == (expected == "o_to"))
        total = sum(c.values())
        if total:
            print(f"  {key}: đúng {correct}/{total} = {100*correct/total:.1f}%")


if __name__ == "__main__":
    main()
