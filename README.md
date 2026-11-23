# 🚗 BTL — Nhận diện biển số xe Việt Nam (xe máy, xe máy điện, ô tô)

Hệ thống **phát hiện (detection)** và **đọc (OCR)** biển số xe Việt Nam với **6 mô hình**
(3 detection + 3 OCR), kèm web (FastAPI + React) để test sau khi huấn luyện.

## ⚠️ Sửa lỗi quan trọng so với bản cũ

Bản cũ bị **deskew sai** trước khi OCR: hàm `deskew_plate` lấy contour sáng lớn nhất
(thường là nền/kính xe, không phải biển), xoay và tạo canvas lớn hơn → làm hỏng 37% crop,
sai tách 2 dòng. Cùng checkpoint, chỉ bỏ deskew:

| Model | Trước (deskew) | Sau (bỏ deskew + maxconf) |
|---|---|---|
| VietOCR | 42.4% val / CER 0.236 | **73.8% val, 73.1% test / CER 0.080** |
| CRNN | 1.2–4.9% val / CER 0.49–0.65 | **52.7% val, 44.6% test / CER 0.226** |

Ngoài ra:
- `crnn_best.pth` cũ là một run lỗi (CER 0.59); checkpoint tốt là `crnn_last.pth`.
- `vietocr_best.pth` cũ (CER 0.2665) tệ hơn `vietocr_best_groupsplit.pth` (CER 0.2324).
- VietOCR giờ chọn layout bằng **max-confidence** (thử ảnh gốc + ảnh tách 2 dòng ghép ngang,
  chọn confidence cao hơn) thay vì chỉ dựa vào tỉ lệ w/h.
- Đã thêm augmentation mạnh, checkpoint mới (`vietocr_clean_best.pth`, `crnn_v2_best.pth`),
  và CRNN dùng backbone **VGG19-BN pretrained** (lấy từ checkpoint VietOCR đã học biển).

> `deskew_plate` vẫn còn trong code nhưng **không còn được gọi** ở pipeline OCR.
> Nếu cần xử lý biển nghiêng, hãy dùng augmentation khi train hoặc một bước rectify có
> kiểm chứng confidence — đừng bật lại deskew cũ.

## 🎯 Tổng quan mô hình

### Detection — phát hiện vị trí biển số (40 epochs + early stopping)

| Vai trò | Mô hình | Cách xây dựng | Kiến trúc |
|---|---|---|---|
| Baseline | **YOLOv8n** | Ultralytics, hyperparams mặc định | one-stage, anchor-free |
| Fine-tune 1 | **YOLOv11s** | Ultralytics, augmentation mạnh + tuning lr | one-stage, anchor-free |
| Fine-tune 2 | **RetinaNet** | ⭐ Tự build PyTorch | one-stage, anchor-based + Focal Loss |

### OCR — đọc kí tự từ crop biển số

| Vai trò | Mô hình | Cách xây dựng | Kiến trúc |
|---|---|---|---|
| Baseline | **PaddleOCR** | Zero-shot (pretrained, không train) | DBNet + SVTR/CTC |
| Fine-tune 1 | **CRNN** | ⭐ Tự build PyTorch | VGG19-BN pretrained + BiLSTM + CTC |
| Fine-tune 2 | **VietOCR** | Pretrained tiếng Việt → fine-tune | VGG19-BN + Seq2Seq Transformer |

> Crop OCR được **giữ nguyên** (không deskew). VietOCR thử 2 layout và chọn confidence cao;
> PaddleOCR giữ ảnh 2 dòng để tự detect, upscale crop nhỏ ≥2× và tắt
> doc-orientation/unwarping; CRNN tách 2 dòng theo shape rồi ghép ngang.

## 📁 Cấu trúc dự án

```
BTL_Plate/
├── configs/               # Cấu hình train từng mô hình (yaml)
├── dataset/               # Dataset (YOLO format + OCR labels)
├── src/
│   ├── data/              # Đọc labels, build charset, EDA
│   ├── detection/         # base + yolov8n/ + yolov11s/ + retinanet/ (tự build)
│   ├── ocr/               # base + paddleocr + crnn/ + vietocr/ + augment + postprocess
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

> 📌 **PaddlePaddle trên Windows chỉ hỗ trợ CPU** — baseline OCR vẫn chạy vì đầu vào
> chỉ là crop biển số nhỏ. Nếu muốn PaddleOCR chạy GPU, dùng Linux/Colab.

## 🏋️ Huấn luyện

```bash
# Detection (40 epochs, early stopping patience=10)
python training/train_detection.py --model yolov8n     # baseline
python training/train_detection.py --model yolov11s    # fine-tune 1
python training/train_detection.py --model retinanet   # fine-tune 2 (tự build)

# OCR
python -m src.ocr.crnn.train        # CRNN VGG + BiLSTM + CTC
python -m src.ocr.vietocr.train     # VietOCR clean + augmentation
# PaddleOCR: baseline zero-shot, không cần train
```

Hoặc dùng entry point:

```bash
python training/train_ocr_crnn.py
python training/train_ocr_vietocr.py
```

Checkpoint:
- `checkpoints/ocr/crnn_final_best.pth` — CRNN final (VGG19-BN + BiLSTM + CTC, beam decode)
- `checkpoints/ocr/vietocr_final_best.pth` — VietOCR final (clean + maxconf/shape_margin)
- `checkpoints/ocr/crnn_v2_best.pth`, `crnn_v2_last.pth`, `crnn_soup.pth` — CRNN clean (best/last/soup)
- `checkpoints/ocr/vietocr_clean_best.pth` — VietOCR clean epoch 3
- `checkpoints/ocr/crnn_best_v1.pth`, `vietocr_best_v1.pth` — baseline tốt trước retrain
- `checkpoints/ocr/archive/` — các checkpoint lỗi cũ (không dùng)

> Các checkpoint xấu trước đây đã được archive. Wrapper tự fallback:
> `vietocr_final_best` → `vietocr_clean_best` → `vietocr_best_v1` → `vietocr_best_groupsplit`;
> `crnn_final_best` → `crnn_v2_best` → `crnn_best_v1` → `crnn_last`.

## 📊 Đánh giá

```bash
python -m src.evaluate.eval_detection     # mAP@0.5, mAP@0.5:0.95, P, R, FPS
python -m src.evaluate.eval_ocr           # CER, Accuracy (raw/post, clean-text)
python -m src.evaluate.benchmark          # Tốc độ từng model + 9 tổ hợp end-to-end
python -m src.evaluate.plots              # Biểu đồ so sánh
python -m src.evaluate.error_analysis     # Error cases + confusion matrix

# So sánh nhiều checkpoint
python scripts/compare_ocr_checkpoints.py --model vietocr \
  --weights checkpoints/ocr/vietocr_best_v1.pth checkpoints/ocr/vietocr_final_best.pth
python scripts/compare_ocr_checkpoints.py --model crnn \
  --weights checkpoints/ocr/crnn_best_v1.pth checkpoints/ocr/crnn_final_best.pth

# Tune layout margin trên val (VietOCR)
python scripts/tune_layout_vietocr.py --weights checkpoints/ocr/vietocr_final_best.pth --split val

# Model soup (trung bình weights)
python scripts/model_soup.py --model crnn \
  --weights checkpoints/ocr/crnn_v2_best.pth checkpoints/ocr/crnn_v2_last.pth \
  --out checkpoints/ocr/crnn_soup.pth
```

Kết quả OCR lưu tại:
- `results/evaluation/ocr/ocr_metrics.json`
- `results/evaluation/ocr/per_sample_<model>.csv`
- `results/train_logs/ocr/vietocr_clean/`, `results/train_logs/ocr/crnn_v2/`

### Kết quả test (361 mẫu, KHÔNG deskew)

| Model | Acc raw | CER raw | Acc post | CER post | Acc clean-text | Ghi chú |
|---|---|---|---|---|---|---|
| VietOCR baseline v1 | 73.13% | 0.0798 | 72.85% | 0.0743 | 72.41% | trước retrain |
| **VietOCR final** | **74.24%** | **0.0761** | **74.24%** | **0.0719** | **72.41%** | shape_margin 0.02 |
| CRNN baseline v1 | 46.81% | 0.2330 | 45.15% | 0.2126 | 47.41% | CNN from scratch |
| **CRNN final** | **66.48%** | **0.0945** | **66.48%** | **0.0870** | **59.48%** | VGG19-BN + beam |

> `Acc clean-text` = chỉ tính 116/361 mẫu test có text **không xuất hiện** trong train/val.
> Đây là thước đo trung thực hơn vì dataset hiện có nhiều biển số trùng text giữa các split
> (train↔test 178 text, val↔test 90 text). Trên nhóm clean, VietOCR vẫn ~72.4% còn CRNN
> tăng từ 47.4% → 59.5%.

### So sánh nhanh trước/sau khi sửa pipeline

| Model | Trước (deskew + checkpoint cũ) | Sau hotfix (bỏ deskew + checkpoint đúng) | Sau retrain |
|---|---|---|---|
| VietOCR | 42.4% val* | 73.1% test | **74.2% test** |
| CRNN | 1.2% test (`crnn_best`) / 4.9% val (`crnn_last`) | 44.6% test | **66.5% test** |

> *VietOCR trước hotfix không đo test vì checkpoint default + deskew; con số 42.4% là val
> với checkpoint `vietocr_best_groupsplit`.

> **Điểm mạnh lớn nhất đến từ việc bỏ deskew + load đúng checkpoint**, không phải từ
> việc train thêm. VietOCR gần như đạt trần dữ liệu hiện tại (~72% trên text chưa thấy);
> CRNN tăng mạnh nhờ backbone VGG19-BN pretrained từ VietOCR + beam search.
>
> **Union của 2 model** (oracle chọn đúng khi một trong hai đúng) đạt **83.1%** toàn bộ
> và **79.3%** trên nhóm clean-text — tiềm năng cho một bước ensemble/verifier ở giai đoạn sau.
> Muốn vượt 85% một cách bền vững cần thêm dữ liệu thật/synthetic, review nhãn (99.8% nhãn
> đang ở trạng thái REVIEW) và có thể tăng độ phân giải/độ lớn model.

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

API tự chọn checkpoint mới nếu có; nếu chưa train xong sẽ dùng baseline `*_best_v1.pth`.
Sau khi train xong, **restart API** để nạp checkpoint mới:
`Get-Process python | Where-Object { $_.CommandLine -like '*uvicorn*' } | Stop-Process -Force`
rồi chạy lại `uvicorn api.main:app --reload --port 8000`.

## 📌 Dataset

- `dataset/detection_dataset/` — YOLO format, 1 class `license_plate` (train 2.277 / val 284 / test 283)
- `dataset/ocr_dataset/` — crop biển số, labels tab-separated `path\ttext` (train 3.060 / val 340 / test 361)
- Charset OCR: `0123456789ABCDEFGHKLMNPRSTUVXYZĐ` (32 kí tự)

> Split hiện tại có một số **text trùng giữa train/val/test** (cùng biển ở ảnh khác).
> `eval_ocr` báo thêm `acc_clean_text` trên tập test không trùng text train/val để
> đánh giá trung thực hơn. Muốn split tuyệt đối sạch, group theo cả source image + text.

## 🔧 Khắc phục sự cố

| Lỗi | Nguyên nhân | Cách xử lý |
|---|---|---|
| `CUDA out of memory` | VRAM 6GB chia sẻ với desktop (WDDM) | Giảm `batch` trong config (VietOCR 24, CRNN 24) |
| `MemoryError` khi spawn worker | Hết RAM hệ thống (16GB bị app chiếm) | Giảm `workers` (đang để 0) |
| `The paging file is too small` | RAM cạn + process cũ còn sót | Đóng app nặng, kiểm tra `Get-Process python` |
| `Dataset images not found` | Ultralytics resolve `path` theo CWD | Code đã tự sinh data.yaml với path tuyệt đối |
| Kết quả OCR thấp bất thường | Load nhầm `*_best.pth` cũ | Kiểm tra log `[vietocr]/[crnn] Đã nạp weights` |

> 💡 Sau khi train bị crash, dọn process zombie trước khi chạy lại:
> `Get-Process python \| Stop-Process -Force`
