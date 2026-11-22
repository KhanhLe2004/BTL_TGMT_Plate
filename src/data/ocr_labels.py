"""Đọc/ghi labels OCR dạng tab-separated: `relative/path/to.jpg\\tTEXT`."""
from __future__ import annotations

from collections import Counter
from pathlib import Path


def read_ocr_labels(txt_path: str | Path) -> list[tuple[Path, str]]:
    """Đọc file labels → [(đường dẫn ảnh TUYỆT ĐỐI, text), ...].

    Đường dẫn ảnh trong file là tương đối so với thư mục chứa file labels.
    """
    txt_path = Path(txt_path)
    base_dir = txt_path.parent
    labels: list[tuple[Path, str]] = []
    with open(txt_path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n").rstrip("\r")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            img_rel, text = parts[0].strip(), parts[1].strip()
            img_path = (base_dir / img_rel).resolve()
            if not img_path.exists():
                img_path = (txt_path.parents[1] / img_rel).resolve()  # fallback: gốc dataset
            labels.append((img_path, text))
    return labels


def write_ocr_labels(txt_path: str | Path, pairs: list[tuple[str | Path, str]]) -> None:
    """Ghi labels: mỗi dòng `path\\ttext` (path tương đối thư mục chứa file)."""
    txt_path = Path(txt_path)
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    base = txt_path.parent
    with open(txt_path, "w", encoding="utf-8") as f:
        for p, text in pairs:
            try:
                rel = Path(p).resolve().relative_to(base)
            except ValueError:
                rel = Path(p)
            f.write(f"{rel.as_posix()}\t{text}\n")


def charset_from_labels(labels: list[tuple[Path, str]]) -> str:
    """Sinh charset đầy đủ (sắp xếp: số → chữ) từ danh sách labels."""
    counter: Counter[str] = Counter()
    for _, text in labels:
        counter.update(text)
    chars = sorted(counter.keys(), key=lambda c: (c.isalpha(), c))
    return "".join(chars)


def label_stats(labels: list[tuple[Path, str]]) -> dict:
    """Thống kê cơ bản: số mẫu, charset, phân bố độ dài, tần suất kí tự."""
    counter: Counter[str] = Counter()
    len_counter: Counter[int] = Counter()
    for _, text in labels:
        counter.update(text)
        len_counter[len(text)] += 1
    return {
        "num_samples": len(labels),
        "charset": sorted(counter.keys()),
        "num_chars": len(counter),
        "max_len": max(len_counter) if len_counter else 0,
        "length_hist": dict(sorted(len_counter.items())),
        "char_freq": dict(sorted(counter.items(), key=lambda x: -x[1])),
    }
