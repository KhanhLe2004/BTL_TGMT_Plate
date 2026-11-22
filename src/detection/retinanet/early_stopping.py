"""Early stopping cho RetinaNet: theo dõi val mAP@0.5, patience=10."""
from __future__ import annotations

from src.utils.early_stopping import EarlyStopping


class RetinaNetEarlyStopping(EarlyStopping):
    """Early stopping: dừng khi val mAP@0.5 không cải thiện 10 epoch liên tiếp."""

    def __init__(self, patience: int = 10) -> None:
        super().__init__(patience=patience)
