"""Phân tích lỗi OCR: error cases, success cases + character confusion matrix.

Chạy:  python -m src.evaluate.error_analysis [--model all] [--limit 10]
Kết quả:
  results/samples/error_cases/{model}.png    — grid ảnh đọc SAI (pred vs target)
  results/samples/success_cases/{model}.png  — grid ảnh đọc ĐÚNG
  results/evaluation/ocr/char_confusion_{model}.png — ma trận nhầm lẫn kí tự
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.ocr_labels import read_ocr_labels
from src.evaluate.metrics import edit_distance
from src.ocr.preprocess import shape_from_crop
from src.utils.common import PROJECT_ROOT, ensure_dir, imread_unicode
from src.utils.logger import get_logger
from src.utils.pipeline_viz import create_compare_grid

log = get_logger(__name__)

TEST_LABELS = PROJECT_ROOT / "dataset" / "ocr_dataset" / "labels" / "test.txt"
ERROR_DIR = ensure_dir(PROJECT_ROOT / "results" / "samples" / "error_cases")
SUCCESS_DIR = ensure_dir(PROJECT_ROOT / "results" / "samples" / "success_cases")
EVAL_DIR = ensure_dir(PROJECT_ROOT / "results" / "evaluation" / "ocr")

OCR_MODELS = {
    "paddleocr": ("src.ocr.paddleocr_model", "PaddleOCRModel"),
    "crnn": ("src.ocr.crnn.model", "CRNNModel"),
    "vietocr": ("src.ocr.vietocr.model", "VietOCRModel"),
    "parseq": ("src.ocr.parseq.model", "PARSeqModel"),
}


def align_chars(pred: str, target: str) -> list[tuple[str | None, str | None]]:
    """Căn chỉnh 2 chuỗi bằng DP (backtrack) → danh sách cặp kí tự."""
    n, m = len(pred), len(target)
    dp = np.zeros((n + 1, m + 1), dtype=int)
    for i in range(1, n + 1):
        dp[i, 0] = i
    for j in range(1, m + 1):
        dp[0, j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i, j] = min(
                dp[i - 1, j] + 1,
                dp[i, j - 1] + 1,
                dp[i - 1, j - 1] + (pred[i - 1] != target[j - 1]),
            )
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and pred[i - 1] == target[j - 1]:
            pairs.append((pred[i - 1], target[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            pairs.append((pred[i - 1], target[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            pairs.append((pred[i - 1], None))  # thừa kí tự
            i -= 1
        else:
            pairs.append((None, target[j - 1]))  # thiếu kí tự
            j -= 1
    return list(reversed(pairs))


def char_confusion_matrix(preds: list[str], targets: list[str], charset: str) -> np.ndarray:
    """Ma trận nhầm lẫn kí tự: conf[target_idx, pred_idx] = số lần thay nhầm."""
    c2i = {c: i for i, c in enumerate(charset)}
    mat = np.zeros((len(charset), len(charset)), dtype=int)
    for p, t in zip(preds, targets):
        for pc, tc in align_chars(p, t):
            if pc is not None and tc is not None and pc != tc and pc in c2i and tc in c2i:
                mat[c2i[tc], c2i[pc]] += 1
    return mat


def plot_confusion(mat: np.ndarray, charset: str, model_name: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(mat, cmap="Reds")
    ax.set_xticks(range(len(charset)), list(charset), fontsize=8)
    ax.set_yticks(range(len(charset)), list(charset), fontsize=8)
    ax.set_xlabel("Kí tự DỰ ĐOÁN")
    ax.set_ylabel("Kí tự ĐÚNG (ground truth)")
    ax.set_title(f"Character Confusion Matrix — {model_name}")
    for i in range(len(charset)):
        for j in range(len(charset)):
            if mat[i, j] > 0:
                ax.text(j, i, str(mat[i, j]), ha="center", va="center", fontsize=6)
    plt.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def analyze_model(key: str, labels: list, charset: str, limit: int = 10) -> None:
    module = importlib.import_module(OCR_MODELS[key][0])
    cls = getattr(module, OCR_MODELS[key][1])
    ocr = cls()

    preds, targets = [], []
    wrong_items: list[tuple[str, np.ndarray, bool, str, str]] = []
    right_items: list[tuple[str, np.ndarray, bool, str, str]] = []
    for img_path, target in labels:
        image = imread_unicode(img_path)
        result = ocr.recognize_oriented(image, plate_shape=shape_from_crop(image))
        pred = result.text
        preds.append(pred)
        targets.append(target)
        label = f"GT: {target}\nPred: {pred}"
        if pred == target:
            right_items.append((label, image, True, pred, target))
        else:
            wrong_items.append((label, image, False, pred, target))

    n = len(labels)
    n_err = len(wrong_items)
    log.info("%s: %d/%d lỗi (%.2f%%)", key, n_err, n, 100 * n_err / n)

    # Grid ảnh đúng/sai
    if wrong_items:
        items = [(l, img, ok) for l, img, ok, _, _ in wrong_items[:limit]]
        create_compare_grid(items, str(ERROR_DIR / f"{key}.png"), cols=3)
    if right_items:
        items = [(l, img, ok) for l, img, ok, _, _ in right_items[:limit]]
        create_compare_grid(items, str(SUCCESS_DIR / f"{key}.png"), cols=3)

    # Character confusion matrix
    mat = char_confusion_matrix(preds, targets, charset)
    plot_confusion(mat, charset, key, EVAL_DIR / f"char_confusion_{key}.png")

    # Danh sách lỗi (text)
    with open(ERROR_DIR / f"{key}_errors.txt", "w", encoding="utf-8") as f:
        for _, _, _, pred, target in wrong_items:
            f.write(f"GT: {target}\tPred: {pred}\tedit={edit_distance(pred, target)}\n")

    ocr.unload()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="all", choices=["all", *OCR_MODELS.keys()])
    parser.add_argument("--limit", type=int, default=10, help="số ảnh mỗi grid")
    parser.add_argument("--n", type=int, default=0, help="giới hạn mẫu phân tích (0=tất cả)")
    args = parser.parse_args()

    labels = read_ocr_labels(TEST_LABELS)
    if args.n:
        labels = labels[: args.n]

    from src.utils.common import load_yaml

    charset = load_yaml(PROJECT_ROOT / "configs/ocr/crnn.yaml")["charset"]

    keys = list(OCR_MODELS.keys()) if args.model == "all" else [args.model]
    for key in keys:
        try:
            analyze_model(key, labels, charset, args.limit)
        except Exception as e:
            log.warning("Bỏ qua %s: %s", key, e)


if __name__ == "__main__":
    main()
