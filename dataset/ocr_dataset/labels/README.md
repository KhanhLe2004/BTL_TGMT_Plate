# labels — group split cho retrain

- Đây là **group split** 80/10/10 theo source + text (thay cho split cũ).
- Split cũ đã archive tại:
  `D:\TGMT\Code\BTL_Plate_archive\ocr_labels_old_split_20261126.zip`
- Group theo:
  - data_add: `manifest.source` (video/session) — manifest đã archive cùng metadata.
  - dataset cũ: source = tên ảnh `xe_XXXX` (không còn manifest gốc) + text biển.
- Tỷ lệ **80/10/10 theo crop**:
  - train: 4195 crop / 2979 ảnh
  - val: 524 crop / 463 ảnh
  - test: 525 crop / 470 ảnh
- Overlap text/source giữa 3 split: **0**.
- **Không move ảnh**; path trong label trỏ tới `dataset/ocr_dataset/images/...` hiện tại.

## Retrain

Config `configs/ocr/vietocr.yaml` và `configs/ocr/crnn.yaml` đã trỏ `labels/`:

```yaml
data:
  train_labels: dataset/ocr_dataset/labels/train.txt
  val_labels: dataset/ocr_dataset/labels/val.txt
  test_labels: dataset/ocr_dataset/labels/test.txt
```

```bash
python training/train_ocr_vietocr.py
python training/train_ocr_crnn.py
```

Không dùng `labels/test.txt` để đánh giá checkpoint cũ (checkpoint đã train trên split cũ).

Report: `group_split_report.json`.
