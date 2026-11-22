"""Sinh charset từ OCR labels và đối chiếu với config.

Chạy:  python -m src.data.build_charset
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.ocr_labels import charset_from_labels, label_stats, read_ocr_labels
from src.utils.common import PROJECT_ROOT, load_yaml

LABEL_FILES = [
    "dataset/ocr_dataset/labels/train.txt",
    "dataset/ocr_dataset/labels/val.txt",
    "dataset/ocr_dataset/labels/test.txt",
]


def main() -> None:
    all_labels = []
    for rel in LABEL_FILES:
        p = PROJECT_ROOT / rel
        labels = read_ocr_labels(p)
        all_labels.extend(labels)
        stats = label_stats(labels)
        print(f"{rel}: {stats['num_samples']} mẫu, max_len={stats['max_len']}, chars={len(stats['charset'])}")

    charset = charset_from_labels(all_labels)
    print(f"\nCharset đầy đủ ({len(charset)} kí tự): {charset}")

    cfg = load_yaml(PROJECT_ROOT / "configs/ocr/crnn.yaml")
    cfg_charset = cfg["charset"]
    missing = set(charset) - set(cfg_charset)
    extra = set(cfg_charset) - set(charset)
    print(f"Charset trong config crnn.yaml ({len(cfg_charset)} kí tự): {cfg_charset}")
    print(f"Thiếu trong config: {sorted(missing) or '—'}")
    print(f"Dư trong config   : {sorted(extra) or '—'}")
    if missing or extra:
        print("\n⚠️  Cập nhật lại 'charset' trong configs/ocr/crnn.yaml cho khớp!")


if __name__ == "__main__":
    main()
