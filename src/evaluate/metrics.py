"""Metric đánh giá detection: mAP (PASCAL VOC 11-point), Precision, Recall.

Dùng chung cho cả 3 detector để đảm bảo so sánh công bằng.
"""
from __future__ import annotations

import numpy as np

from src.detection.base import Box
from src.detection.utils import _iou


def compute_voc_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """Average Precision theo phép nội suy 11 điểm (PASCAL VOC)."""
    recall = np.asarray(recall, dtype=np.float64)
    precision = np.asarray(precision, dtype=np.float64)
    ap = 0.0
    for t in np.arange(0.0, 1.1, 0.1):
        p = precision[recall >= t]
        if p.size:
            ap += float(p.max())
    return ap / 11.0


def compute_map(
    predictions: list[list[Box]],
    ground_truths: list[list[Box]],
    iou_thresh: float = 0.5,
    conf_thresh: float = 0.0,
) -> dict:
    """Tính mAP@iou_thresh trên toàn bộ ảnh.

    Args:
        predictions: predictions[i] = danh sách Box dự đoán của ảnh i
        ground_truths: ground_truths[i] = danh sách Box GT của ảnh i
        iou_thresh: ngưỡng IoU coi là khớp
        conf_thresh: chỉ xét prediction có confidence ≥ ngưỡng này

    Returns:
        dict: mAP, precision, recall, tp, fp, n_gt
    """
    all_preds: list[tuple[int, Box]] = []
    for img_idx, boxes in enumerate(predictions):
        for b in boxes:
            if b.confidence >= conf_thresh:
                all_preds.append((img_idx, b))

    # Sắp xếp theo confidence giảm dần
    all_preds.sort(key=lambda x: -x[1].confidence)

    # Đánh dấu GT nào đã được match
    gt_matched: list[list[bool]] = [[False] * len(gts) for gts in ground_truths]
    n_gt_total = sum(len(gts) for gts in ground_truths)

    tp = np.zeros(len(all_preds))
    fp = np.zeros(len(all_preds))

    for i, (img_idx, pred) in enumerate(all_preds):
        gts = ground_truths[img_idx]
        best_iou, best_j = 0.0, -1
        for j, gt in enumerate(gts):
            if gt_matched[img_idx][j]:
                continue
            iou = _iou(pred, gt)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_j >= 0 and best_iou >= iou_thresh:
            tp[i] = 1
            gt_matched[img_idx][best_j] = True
        else:
            fp[i] = 1

    tp_cum, fp_cum = np.cumsum(tp), np.cumsum(fp)
    recall = tp_cum / n_gt_total if n_gt_total else np.zeros_like(tp_cum)
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    mAP = compute_voc_ap(recall, precision)

    return {
        "mAP": float(mAP),
        "precision": float(precision[-1]) if len(precision) else 0.0,
        "recall": float(recall[-1]) if len(recall) else 0.0,
        "tp": int(tp.sum()),
        "fp": int(fp.sum()),
        "n_gt": n_gt_total,
    }


def compute_pr_at_conf(
    predictions: list[list[Box]],
    ground_truths: list[list[Box]],
    iou_thresh: float = 0.5,
    conf_thresh: float = 0.25,
) -> dict:
    """Precision/Recall đơn giản tại 1 ngưỡng confidence (mỗi prediction lấy top-1)."""
    tp = fp = 0
    gt_matched: list[list[bool]] = [[False] * len(gts) for gts in ground_truths]
    for img_idx, preds in enumerate(predictions):
        for pred in preds:
            if pred.confidence < conf_thresh:
                continue
            gts = ground_truths[img_idx]
            best_iou, best_j = 0.0, -1
            for j, gt in enumerate(gts):
                if gt_matched[img_idx][j]:
                    continue
                iou = _iou(pred, gt)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_j >= 0 and best_iou >= iou_thresh:
                tp += 1
                gt_matched[img_idx][best_j] = True
            else:
                fp += 1
    n_gt = sum(len(g) for g in ground_truths)
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / n_gt if n_gt else 0.0,
        "tp": tp,
        "fp": fp,
        "n_gt": n_gt,
    }


# ============================================================
# Metric OCR: CER (Character Error Rate) & Accuracy
# ============================================================
def edit_distance(a: str, b: str) -> int:
    """Khoảng cách Levenshtein (DP)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _check_lengths(predictions: list[str], targets: list[str]) -> None:
    if len(predictions) != len(targets):
        raise ValueError(
            f"Số prediction ({len(predictions)}) != số target ({len(targets)}); "
            "không được âm thầm cắt bớt khi tính metric."
        )


def cer(predictions: list[str], targets: list[str]) -> float:
    """Character Error Rate trung bình (càng thấp càng tốt)."""
    _check_lengths(predictions, targets)
    total_ed = sum(edit_distance(p, t) for p, t in zip(predictions, targets))
    total_len = sum(len(t) for t in targets)
    return total_ed / total_len if total_len else 1.0


def accuracy(predictions: list[str], targets: list[str]) -> float:
    """Tỉ lệ mẫu đọc ĐÚNG HOÀN TOÀN (exact match)."""
    _check_lengths(predictions, targets)
    correct = sum(1 for p, t in zip(predictions, targets) if p == t)
    return correct / len(predictions) if predictions else 0.0
