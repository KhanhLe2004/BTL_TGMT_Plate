# labels_group — group split cho retrain

- Tạo từ `dataset/ocr_dataset/labels` (merged 2026-11-26).
- Group theo **source + text**:
  - data_add mới: source lấy từ `dataset/data_add_processed/manifest.csv` (video/session).
  - dataset cũ: source = tên ảnh `xe_XXXX` (không còn manifest gốc).
- Tỷ lệ **80/10/10 theo crop**:
  - train: 4195 crop / 2979 ảnh
  - val: 524 crop / 463 ảnh
  - test: 525 crop / 470 ảnh
- Overlap text/source giữa 3 split: **0**.
- **Không move ảnh**; path trong label vẫn trỏ tới `dataset/ocr_dataset/images/...` hiện tại.

## Dùng cho retrain

Sửa `configs/ocr/vietocr.yaml` và `configs/ocr/crnn.yaml`:

```yaml
data:
  train_labels: dataset/ocr_dataset/labels_group/train.txt
  val_labels: dataset/ocr_dataset/labels_group/val.txt
  test_labels: dataset/ocr_dataset/labels_group/test.txt
```

Sau đó retrain:

```bash
python training/train_ocr_vietocr.py
python training/train_ocr_crnn.py
```

Không dùng `labels_group/test.txt` để đánh giá checkpoint cũ (checkpoint đã train trên split cũ).

Report: `group_split_report.json`.
