"""Early stopping cho CRNN: theo dõi val Accuracy (bù CER), patience=10."""
from __future__ import annotations

from src.utils.early_stopping import EarlyStopping


class CRNNEarlyStopping(EarlyStopping):
    """Dừng khi val Accuracy không tăng 10 epoch liên tiếp."""

    def __init__(self, patience: int = 10) -> None:
        super().__init__(patience=patience)
