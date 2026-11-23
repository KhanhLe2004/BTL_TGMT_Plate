# 🚗 BTL — Nhận diện biển số xe Việt Nam (xe máy, xe máy điện, ô tô)

Hệ thống **phát hiện (detection)** và **đọc (OCR)** biển số xe Việt Nam với **6 mô hình**
(3 detection + 3 OCR), kèm web (FastAPI + React) để test sau khi huấn luyện.

## 🎯 Tổng quan mô hình

### Detection — phát hiện vị trí biển số (40 epochs + early stopping)

| Vai trò | Mô hình | Cách xây dựng | Kiến trúc |
|---|---|---|---|
| Baseline | **YOLOv8n** | Ultralytics, hyperparams mặc định | one-stage, anchor-free |
| Fine-tune 1 | **YOLOv11s** | Ultralytics, augmentation mạnh + tuning lr | one-stage, anchor-free |
| Fine-tune 2 | **RetinaNet** | ⭐ Tự build PyTorch | one-stage, anchor-based + Focal Loss |

### OCR — đọc kí tự từ crop biển số (80–120 epochs + early stopping)

| Vai trò | Mô hình | Cách xây dựng | Kiến trúc |
|---|---|---|---|
| Baseline | **PaddleOCR** | Zero-shot (pretrained, không train; version theo PaddleOCR cài đặt) | DBNet + SVTR/CTC |
| Fine-tune 1 | **CRNN** | ⭐ Tự build PyTorch | CNN + BiLSTM + CTC |
| Fine-tune 2 | **VietOCR** | Pretrained tiếng Việt → fine-tune | VGG19 + Seq2Seq Transformer |

> Crop OCR được **deskew** trước khi đọc (guard góc 5–40°, crop ≥96px).
> PaddleOCR giữ ảnh 2 dòng để tự detect, upscale crop nhỏ ≥2× và tắt
> doc-orientation/unwarping để tránh tự xoay sai; CRNN/VietOCR tách dòng theo shape.

## 📁 Cấu trúc dự án

```
BTL_Plate/
├── configs/               # Cấu hình train từng mô hình (yaml)
├── dataset/               # Dataset (YOLO format + OCR labels)
├── src/
│   ├── data/              # Đọc labels, build charset, EDA
│   ├── detection/         # base + yolov8n/ + yolov11s/ + retinanet/ (tự build)
│   ├── ocr/               # base + paddleocr + crnn/ (tự build) + vietocr/ + postprocess
│   ├── pipeline/          # end_to_end: detect → crop → ocr → chuẩn hoá
│   ├── evaluate/          # eval detection/ocr, biểu đồ, phân tích lỗi, benchmark
│   └── utils/             # visualize, pipeline_viz, logger, common
├── training/              # Điểm vào train từng mô hình
├── checkpoints/           # Weights tốt nhất (không commit)
├── api/                   # Backend FastAPI
├── web/                   # Frontend React + Vite + Tailwind
├── notebooks/             # EDA, train, tổng hợp biểu đồ
├── tests/
└── results/               # Biểu đồ train, đánh giá, ảnh pipeline, samples (không commit)
```

## ⚙️ Cài đặt

```bash
# 1. Tạo môi trường ảo (khuyến nghị)
python -m venv .venv
.venv\Scripts\activate

# 2. Cài dependencies
pip install -r requirements.txt

# 3. Kiểm tra GPU
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

> 📌 **PaddlePaddle trên Windows chỉ hỗ trợ CPU** — baseline OCR vẫn nhanh vì đầu vào
> chỉ là crop biển số nhỏ (32×128). Nếu muốn PaddleOCR chạy GPU, dùng Linux/Colab.

## 🏋️ Huấn luyện

```bash
# Detection (40 epochs, early stopping patience=10)
python training/train_detection.py --model yolov8n     # baseline
python training/train_detection.py --model yolov11s    # fine-tune 1
python training/train_detection.py --model retinanet   # fine-tune 2 (tự build)

# OCR
python training/train_ocr_crnn.py                      # fine-tune 1 (tự build)
python training/train_ocr_vietocr.py                   # fine-tune 2
# PaddleOCR: baseline zero-shot, không cần train
```

Kết quả train (biểu đồ loss, mAP, CER) tự lưu vào `results/train_logs/`.
Weights tốt nhất lưu vào `checkpoints/`.

> RetinaNet chỉ resume khi truyền `--resume`; không tự resume từ `last.pth` nữa.
> Các trainer tự viết đều set seed (`seed: 42`) để tái lập kết quả.
>
> **Lưu ý checkpoint OCR:** CRNN/VietOCR hiện có được train trước khi sửa cách
> xác định shape 2 dòng. Sau khi sửa, nên chạy lại `eval_ocr` và retrain OCR
> để checkpoint phản ánh đúng preprocessing mới.

## 📊 Đánh giá

```bash
python -m src.evaluate.eval_detection     # mAP@0.5, mAP@0.5:0.95, P, R, FPS cho cả 3 detector
python -m src.evaluate.eval_ocr           # CER, Accuracy (trước/sau postprocess)
python -m src.evaluate.benchmark          # Tốc độ từng model + 9 tổ hợp end-to-end
python -m src.evaluate.plots              # Toàn bộ biểu đồ so sánh → results/evaluation/
python -m src.evaluate.error_analysis     # Error cases → results/samples/
```

## 🌐 Chạy hệ thống web

```bash
# Backend (terminal 1)
uvicorn api.main:app --reload --port 8000

# Frontend (terminal 2)
cd web
npm install
npm run dev        # http://localhost:5173 (proxy /api → 8000)
```

- **Trang Test**: upload ảnh → chọn detector + OCR → xem box, text, confidence, thời gian
- **Trang So sánh**: chạy 3×3 = 9 tổ hợp trên 1 ảnh
- **Trang Lịch sử**: xem lại + export CSV

## 📌 Dataset

- `dataset/detection_dataset/` — YOLO format, 1 class `license_plate` (train 2.277 / val 284 / test 283)
- `dataset/ocr_dataset/` — crop biển số, labels tab-separated `path\ttext` (train 3.060 / val 340 / test 361)
- Charset OCR: `0123456789ABCDEFGHKLMNPRSTUVXYZĐ` (32 kí tự)

## 🔧 Khắc phục sự cố

| Lỗi | Nguyên nhân | Cách xử lý |
|---|---|---|
| `CUDA out of memory` | VRAM 6GB chia sẻ với desktop (WDDM) | Giảm `batch` trong config (đã để 8) |
| `MemoryError` khi spawn worker | Hết RAM hệ thống (16GB bị app chiếm) | Giảm `workers` trong config (CRNN/VietOCR đang để 0; YOLOv11s/RetinaNet để 2) |
| `The paging file is too small` | RAM cạn + process cũ còn sót | Đóng app nặng, kiểm tra `Get-Process python` |
| `Dataset images not found` | Ultralytics resolve `path` theo CWD | Code đã tự sinh data.yaml với path tuyệt đối |

> 💡 Sau khi train bị crash, dọn process zombie trước khi chạy lại:
> `Get-Process python \| Stop-Process -Force`
