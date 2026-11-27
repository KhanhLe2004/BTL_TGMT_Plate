"""Ma trận nhầm lẫn ký tự OCR cho CRNN, VietOCR và PARSeq.

Mỗi ma trận chỉ dùng các mẫu sai có cùng độ dài với nhãn để tránh căn chuỗi
làm sai lệch thống kê. Mỗi lỗi được tính là một phép thay thế tại đúng vị trí
ký tự; các mẫu lệch độ dài được thống kê riêng.

Tạo:
  docs/baocao/hinh/f65_char_confusion_parseq.png
  docs/baocao/hinh/f66_char_confusion_vietocr.png
  docs/baocao/hinh/f67_char_confusion_crnn.png
  results/evaluation/ocr_60ep/char_confusion_<model>.csv
  results/evaluation/ocr_60ep/char_confusion_summary.csv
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

MODELS = [
    ("parseq", "PARSeq 60 epoch", "f65_char_confusion_parseq.png"),
    ("vietocr", "VietOCR 60 epoch", "f66_char_confusion_vietocr.png"),
    ("crnn", "CRNN baseline", "f67_char_confusion_crnn.png"),
]


def char_key(c: str) -> tuple[int, str]:
    return (0 if c.isdigit() else 1, c)


def collect(rows: list[dict]):
    target_counts = Counter()
    for r in rows:
        target_counts.update(r["target"])

    pairs = Counter()
    n_wrong = n_same = n_diff = 0
    for r in rows:
        if r["correct_raw"] == "1":
            continue
        n_wrong += 1
        if len(r["target"]) != len(r["pred_raw"]):
            n_diff += 1
            continue
        n_same += 1
        for a, b in zip(r["target"], r["pred_raw"]):
            if a != b:
                pairs[(a, b)] += 1

    return target_counts, pairs, n_wrong, n_same, n_diff


def make_matrix(model: str, name: str, filename: str, summary: list[dict]) -> None:
    p = EVAL / f"per_sample_{model}.csv"
    with open(p, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    target_counts, pairs, n_wrong, n_same, n_diff = collect(rows)
    labels = sorted({c for pair in pairs for c in pair}, key=char_key)
    idx = {c: i for i, c in enumerate(labels)}
    mat = np.zeros((len(labels), len(labels)), dtype=np.int32)
    for (a, b), n in pairs.items():
        mat[idx[a], idx[b]] += n

    # Lưu counts kèm tần suất ký tự đích để tính tỉ lệ khi cần.
    csv_path = EVAL / f"char_confusion_{model}.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target\\pred"] + labels + ["target_count"])
        for a in labels:
            w.writerow([a] + mat[idx[a]].tolist() + [target_counts[a]])

    vmax = max(1, int(mat.max()))
    n_subs = int(mat.sum())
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
        f"{name} — ma trận nhầm lẫn ký tự thay thế\n"
        f"({n_same} mẫu sai cùng độ dài, {n_subs} lỗi thay thế)",
        fontsize=10,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Số lỗi thay thế", fontsize=8)
    fig.tight_layout()
    out = OUT / filename
    fig.savefig(out)
    plt.close(fig)

    dd = sum(n for (a, b), n in pairs.items() if a.isdigit() and b.isdigit())
    dl = sum(n for (a, b), n in pairs.items() if a.isdigit() and not b.isdigit())
    ld = sum(n for (a, b), n in pairs.items() if not a.isdigit() and b.isdigit())
    ll = sum(n for (a, b), n in pairs.items() if not a.isdigit() and not b.isdigit())
    top_pair, top_count = pairs.most_common(1)[0]
    summary.append({
        "model": model,
        "name": name,
        "wrong": n_wrong,
        "same_length": n_same,
        "diff_length": n_diff,
        "substitutions": n_subs,
        "digit_digit": dd,
        "digit_letter": dl,
        "letter_digit": ld,
        "letter_letter": ll,
        "top_pair": f"{top_pair[0]}->{top_pair[1]}",
        "top_count": top_count,
    })

    print(
        f"{model}: wrong={n_wrong} same={n_same} diff={n_diff} subs={n_subs} "
        f"dd={dd} dl={dl} ld={ld} ll={ll} top={top_pair[0]}->{top_pair[1]} ({top_count})"
    )
    print("saved", out)
    print("saved", csv_path)


def main() -> None:
    summary: list[dict] = []
    for model, name, filename in MODELS:
        make_matrix(model, name, filename, summary)

    summary_path = EVAL / "char_confusion_summary.csv"
    with open(summary_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print("saved", summary_path)


if __name__ == "__main__":
    main()
