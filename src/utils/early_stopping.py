"""Early stopping dùng chung cho các vòng lặp train tự viết (RetinaNet, CRNN, VietOCR).

Theo dõi 1 metric trên tập val (càng lớn càng tốt):
- RetinaNet: val mAP@0.5
- CRNN / VietOCR: -(val CER) hoặc val Accuracy
"""
from __future__ import annotations


class EarlyStopping:
    """Dừng sớm khi metric không cải thiện `patience` epoch liên tiếp."""

    def __init__(self, patience: int = 10, min_delta: float = 0.0) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("-inf")
        self.best_epoch = -1
        self.counter = 0
        self.early_stop = False

    def __call__(self, metric: float, epoch: int) -> bool:
        """Gọi mỗi epoch với metric val.

        Returns:
            True nếu metric cải thiện kỉ lục (nên lưu checkpoint), False nếu không.
        """
        if metric > self.best + self.min_delta:
            self.best = metric
            self.best_epoch = epoch
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.early_stop = True
        return False

    @property
    def state(self) -> str:
        return (
            f"best={self.best:.4f} (epoch {self.best_epoch}) | "
            f"không cải thiện: {self.counter}/{self.patience}"
        )
