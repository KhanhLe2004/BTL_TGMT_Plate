"""Ma trận nhầm lẫn ký tự OCR (PARSeq 60 epoch).

Chỉ dùng 66 mẫu sai có cùng độ dài với nhãn để tránh căn chuỗi làm sai lệch
thống kê. Mỗi lỗi được tính là một phép thay thế tại đúng vị trí ký tự.
5 mẫu lệch độ dài được phân tích riêng trong báo cáo.

Tạo:
  docs/baocao/hinh/f65_char_confusion_parseq.png
  results/evaluation/ocr_60ep/char_confusion_parseq.csv
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "results" / "evaluation" / "ocr_60ep"
OUT = ROOT / "docs" / "baocao" / "hinh"
OUT.mkdir(parents=True, exist_ok=True)


def char_key(c: str) -> tuple[int, str]:
    return (0 if c.isdigit() else 1, c)


def main() -> None:
    p = EVAL / "per_sample_parseq.csv"
    with open(p, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    # Đếm số lần xuất hiện của từng ký tự đích trên toàn bộ 525 crop.
    target_counts = Counter()
    for r in rows:
        target_counts.update(r["target"])

    pairs = Counter()
    n_wrong = 0
    n_same_len = 0
    n_diff_len = 0
    for r in rows:
        if r["correct_raw"] == "1":
            continue
        n_wrong += 1
        if len(r["target"]) != len(r["pred_raw"]):
            n_diff_len += 1
            continue
        n_same_len += 1
        for a, b in zip(r["target"], r["pred_raw"]):
            if a != b:
                pairs[(a, b)] += 1

    labels = sorted({c for pair in pairs for c in pair}, key=char_key)
    idx = {c: i for i, c in enumerate(labels)}
    mat = np.zeros((len(labels), len(labels)), dtype=np.int32)
    for (a, b), n in pairs.items():
        mat[idx[a], idx[b]] += n

    # Lưu counts kèm tần suất ký tự đích để tính tỉ lệ khi cần.
    csv_path = EVAL / "char_confusion_parseq.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target\\pred"] + labels + ["target_count"])
        for a in labels:
            w.writerow([a] + mat[idx[a]].tolist() + [target_counts[a]])

    vmax = max(1, int(mat.max()))
    fig, ax = plt.subplots(figsize=(7.8, 7.2))
    im = ax.imshow(mat, cmap="Reds", vmin=0, vmax=vmax, interpolation="nearest")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlabel("Ký tự dự đoán")
    ax.set_ylabel("Ký tự đích")

    # Ghi số lỗi vào từng ô để tránh đọc màu quá mức.
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = int(mat[i, j])
            if v:
                ax.text(
                    j, i, str(v), ha="center", va="center", fontsize=6.2,
                    color="white" if v > 0.55 * vmax else "#333333",
                )

    ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.6)
    ax.tick_params(which="minor", length=0)

    ax.set_title(
        "PARSeq 60 epoch — ma trận nhầm lẫn ký tự thay thế\n"
        f"({n_same_len} mẫu sai cùng độ dài, {int(mat.sum())} lỗi thay thế)",
        fontsize=10,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Số lỗi thay thế", fontsize=8)
    fig.tight_layout()
    out = OUT / "f65_char_confusion_parseq.png"
    fig.savefig(out)
    plt.close(fig)

    print("wrong samples:", n_wrong, "| same length:", n_same_len, "| diff length:", n_diff_len)
    print("substitutions:", int(mat.sum()))
    print("saved", out)
    print("saved", csv_path)


if __name__ == "__main__":
    main()
