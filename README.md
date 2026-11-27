# BTL — Nhận diện biển số xe Việt Nam (6 mô hình)

Hệ thống phát hiện biển số và đọc ký tự cho biển xe máy, xe máy điện và ô tô, tổ chức theo chiến lược **baseline from-scratch + transfer learning**.

## Bộ 6 mô hình

| Vai trò | Phát hiện | Nhận dạng |
|---|---|---|
| Baseline from-scratch | YOLOv8n scratch (`configs/detection/yolov8n_scratch.yaml`) | CRNN baseline (`configs/ocr/crnn_baseline.yaml`) |
| Transfer 1 | YOLOv8n COCO (`configs/detection/yolov8n_baseline.yaml`) | VietOCR (`configs/ocr/vietocr.yaml`) |
| Transfer 2 | YOLOv11s COCO (`configs/detection/yolov11s_finetune.yaml`) | PARSeq (`configs/ocr/parseq.yaml`) |

- YOLOv8n scratch và YOLOv8n COCO dùng cùng kiến trúc, dữ liệu và lịch huấn luyện; chỉ khác khởi tạo.
- CRNN baseline là mô hình nhỏ huấn luyện từ đầu; VietOCR và PARSeq là hai mô hình lớn hơn có pretrained.
- Các mô hình cũ (RetinaNet, PaddleOCR, CRNN-VGG, checkpoint cũ) đã được lưu trữ trong `archive/unrelated_20261127/` và không còn trong pipeline, benchmark hay báo cáo.

## Dữ liệu

- Phát hiện: 3.216 ảnh train / 401 validation / 401 test, một lớp `license_plate`.
- Nhận dạng: 4.195 crop train / 524 validation / 525 test, charset 32 ký tự.
- Nhãn nhận dạng chia nhóm 80/10/10 theo nguồn ảnh và chuỗi biển; file nhãn quyết định tập, không dùng tên thư mục ảnh.

## Cài đặt

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Huấn luyện 6 mô hình

```bash
python training/train_detection.py --model yolov8n_scratch
python training/train_detection.py --model yolov8n
python training/train_detection.py --model yolov11s

python training/train_ocr_crnn.py --config configs/ocr/crnn_baseline.yaml
python training/train_ocr_vietocr.py
python training/train_ocr_parseq.py
```

Hoặc chạy tuần tự:

```bash
python scripts/train_all.py
```

Checkpoint nằm trong `checkpoints/detection/` và `checkpoints/ocr/`.

## Đánh giá

```bash
python -m src.evaluate.eval_detection
python -m src.evaluate.eval_ocr
python -m src.evaluate.benchmark
```

- `eval_detection`: 3 detector, mAP@0.5, mAP@0.75, mAP@0.5:0.95, Precision/Recall, FPS.
- `eval_ocr`: 3 OCR, accuracy và CER trước/sau hậu xử lý.
- `benchmark`: 9 tổ hợp detector × OCR.

Kết quả ghi vào `results/evaluation/`; hình báo cáo tạo bằng:

```bash
python docs/baocao/make_figures.py
python docs/baocao/build_docx.py
```

## Demo

```bash
uvicorn api.main:app --reload --port 8000
cd web
npm install
npm run dev
```

Giao diện tại http://localhost:5173 gồm Test, So sánh và Lịch sử.

Demo bật thêm bộ phân xử **ngữ cảnh xe** (YOLOv8n COCO) cho biển 8 ký tự 4/4 nhập nhằng giữa ô tô cũ và xe máy cũ. Thành phần này chỉ dùng cho demo, không nằm trong 6 mô hình so sánh và không dùng trong benchmark.

Demo cũng bật **bộ lọc chất lượng crop**: biển bị cắt/nửa biển chỉ giữ ảnh crop, bỏ OCR và để `plate_text` rỗng. Bộ lọc này chỉ dùng cho demo, không dùng trong đánh giá/benchmark. Checkpoint `checkpoints/ocr/crop_quality.pth` chỉ lưu cục bộ (không push GitHub); nếu thiếu, bước lọc được bỏ qua.

## Kết quả test (27/11/2026)

Huấn luyện 6 mô hình tuần tự trong khoảng **10 giờ 12 phút** trên RTX 3060 Laptop 6 GB.

### Phát hiện (401 ảnh, 591 biển)

| Mô hình | mAP@0,5 | mAP@0,5:0,95 | Precision | Recall |
|---|---:|---:|---:|---:|
| YOLOv8n scratch | 0,903 | 0,695 | 0,879 | 0,931 |
| YOLOv8n COCO | 0,906 | 0,716 | 0,906 | 0,944 |
| YOLOv11s COCO | 0,907 | 0,654 | 0,889 | 0,961 |

### Nhận dạng (525 crop)

| Mô hình | Accuracy | CER | Accuracy sau hậu xử lý | CER sau hậu xử lý |
|---|---:|---:|---:|---:|
| CRNN baseline | 31,24% | 21,09% | 29,90% | 19,77% |
| VietOCR 60 epoch | 68,57% | 11,00% | 67,43% | 10,51% |
| PARSeq 60 epoch | 86,48% | 3,13% | 85,33% | 3,29% |

### Benchmark end-to-end (ms/ảnh)

| Tổ hợp | Thời gian |
|---|---:|
| YOLOv8n COCO + CRNN | 144,7 |
| YOLOv8n COCO + PARSeq | 322,0 |
| YOLOv11s COCO + PARSeq | 411,2 |

Báo cáo đầy đủ: `docs/baocao/BaoCao_BTL_NhanDienBienSoXe.docx`. Hậu xử lý hiện làm giảm nhẹ accuracy của cả ba mô hình OCR; kết quả chính nên lấy trước hậu xử lý.

## Cấu trúc chính

```
configs/            cấu hình 6 mô hình
dataset/            nhãn phát hiện (YOLO) và nhận dạng (crop + text)
src/detection/      YOLOv8n, YOLOv11s
src/ocr/            CRNN, VietOCR, PARSeq
src/pipeline/       detect → crop → OCR → hậu xử lý
src/evaluate/       đánh giá và benchmark
training/           entry point huấn luyện
api/, web/          demo FastAPI + React
docs/baocao/        nguồn báo cáo, script hình và file .docx
archive/            mô hình/kết quả cũ đã lưu trữ
```
