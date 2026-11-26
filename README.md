# 🚗 BTL — Nhận diện biển số xe Việt Nam (xe máy, xe máy điện, ô tô)

Hệ thống **phát hiện (detection)** và **đọc (OCR)** biển số xe Việt Nam với **7 mô hình**
(3 detection + 4 OCR), kèm web (FastAPI + React) để test sau khi huấn luyện.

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

> `src.ocr.preprocess.deskew_plate` (contour cũ) vẫn còn để tương thích import nhưng
> **không còn được gọi**. Deskew mới nằm ở `src.ocr.orientation.deskew_plate`: ước lượng
> góc bằng projection profile, chỉ xoay góc nhỏ và chỉ giữ nếu kết quả OCR tốt hơn;
> đi kèm orientation TTA 0/90/180/270. Vì vậy không tái tạo lỗi deskew contour cũ.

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
| Fine-tune 3 | **PARSeq** | Official `baudm/parseq` → fine-tune | ViT encoder + Transformer decoder (permuted LM) |

> Crop OCR được deskew nhẹ + **orientation TTA 0/90/180/270** khi inference/eval
> (tắt bằng `OCR_ORIENTATION=0` hoặc `--no-orientation`).
> PaddleOCR giữ ảnh 2 dòng để tự detect, upscale crop nhỏ ≥2× và tắt doc-orientation/unwarping.
> VietOCR thử 2 layout và chọn confidence cao; CRNN tách 2 dòng theo shape rồi ghép ngang;
> PARSeq dùng layout 1 dòng (2 dòng được hstack trước khi đưa vào model).
>
> Với biển 2 dòng, parser kết hợp **shape + số ký tự dòng trên/dưới + độ dài text**:
> ô tô 5 số thường 3/5, xe máy 4 số cũ thường 4/4; 7 ký tự là 3/4 (ô tô cũ 4 số)
> hoặc 2/5 (xe máy 3 số cũ, ví dụ 31 / 818-N1). Nếu không đủ chắc, parser giữ shape
> và ghi chú thay vì ép loại xe.
>
> Riêng ca **8 ký tự, 4/4** (text/shape giống nhau giữa ô tô cũ và xe máy cũ), pipeline
> dùng thêm **ngữ cảnh phương tiện**: YOLOv8n COCO phát hiện car/motorcycle quanh biển,
> fallback theo màu biển (vàng/xanh/đỏ thiên về ô tô). Tắt bằng `VEHICLE_CONTEXT=0`.
> Ví dụ ô tô 2 ký tự series: `99H1-5541`; xe máy 4 số cũ: `99-H1-5541`.
>
> **Quality gate**: crop giống `dataset/ocr_dataset/skipped` (partial/cut/mờ/nhỏ) vẫn được giữ box
> nhưng **bỏ OCR, text để trống**, đánh dấu `ocr_skipped=true`. Checkpoint MobileNetV3-Small
> `checkpoints/ocr/crop_quality.pth`; train bằng `python training/train_crop_quality.py`.
> Tắt bằng `OCR_QUALITY_GATE=0`; chỉnh ngưỡng bằng `OCR_QUALITY_THRESHOLD` (mặc định lấy từ checkpoint).
> Ngưỡng 0.85: trên val/test ~1% crop sạch bị bỏ nhầm; crop cắt mạnh/mờ/nhỏ bị bỏ OCR.

## 📁 Cấu trúc dự án

```
BTL_Plate/
├── configs/               # Cấu hình train từng mô hình (yaml)
├── dataset/               # Dataset (YOLO format + OCR labels)
├── src/
│   ├── data/              # Đọc labels, build charset, EDA
│   ├── detection/         # base + yolov8n/ + yolov11s/ + retinanet/ (tự build)
│   ├── ocr/               # base + orientation + paddleocr + crnn/ + vietocr/ + parseq/ + augment + postprocess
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
python -m src.ocr.parseq.train      # PARSeq official fine-tune
python training/train_crop_quality.py  # quality gate crop skipped/partial
# PaddleOCR: baseline zero-shot, không cần train
```

Hoặc dùng entry point:

```bash
python training/train_ocr_crnn.py
python training/train_ocr_vietocr.py
python training/train_ocr_parseq.py
```

Checkpoint:
- `checkpoints/ocr/crnn_final_best.pth` — CRNN final (VGG19-BN + BiLSTM + CTC, beam decode)
- `checkpoints/ocr/vietocr_final_best.pth` — VietOCR final (clean + maxconf/shape_margin)
- `checkpoints/ocr/crnn_v2_best.pth`, `crnn_v2_last.pth`, `crnn_soup.pth` — CRNN clean (best/last/soup)
- `checkpoints/ocr/vietocr_clean_best.pth` — VietOCR clean epoch 3
- `checkpoints/ocr/crnn_best_v1.pth`, `vietocr_best_v1.pth` — baseline tốt trước retrain
- `checkpoints/ocr/parseq_best.pth` — PARSeq fine-tune (charset 32 ký tự VN); chưa có thì
  `PARSeqModel` dùng pretrained official zero-shot, độ chính xác thấp hơn rõ rệt
- `checkpoints/ocr/archive/` — các checkpoint lỗi cũ (không dùng)

> Các checkpoint xấu trước đây đã được archive. Wrapper tự fallback:
> `vietocr_final_best` → `vietocr_clean_best` → `vietocr_best_v1` → `vietocr_best_groupsplit`;
> `crnn_final_best` → `crnn_v2_best` → `crnn_best_v1` → `crnn_last`.

## 📊 Đánh giá

```bash
python -m src.evaluate.eval_detection     # mAP@0.5, mAP@0.5:0.95, P, R, FPS
python -m src.evaluate.eval_ocr           # CER, Accuracy (raw/post, clean-text)
python -m src.evaluate.eval_ocr --no-orientation   # tắt deskew + orientation TTA
python -m src.evaluate.benchmark          # Tốc độ từng model + các tổ hợp detector×OCR
python -m src.evaluate.plots              # Biểu đồ so sánh
python -m src.evaluate.error_analysis     # Error cases + confusion matrix

# So sánh nhiều checkpoint
python scripts/compare_ocr_checkpoints.py --model vietocr \
  --weights checkpoints/ocr/vietocr_best_v1.pth checkpoints/ocr/vietocr_final_best.pth
python scripts/compare_ocr_checkpoints.py --model crnn \
  --weights checkpoints/ocr/crnn_best_v1.pth checkpoints/ocr/crnn_final_best.pth

# Tune layout margin trên val (VietOCR)
python scripts/tune_layout_vietocr.py --weights checkpoints/ocr/vietocr_final_best.pth --split val
```

Kết quả OCR lưu tại:
- `results/evaluation/ocr/ocr_metrics.json`
- `results/evaluation/ocr/per_sample_<model>.csv`

### Kết quả test (361 mẫu cũ, KHÔNG deskew)

> Số liệu dưới đây đo trên split test **trước khi merge** data_add (361 mẫu).
> Test hiện tại (group split) có 525 mẫu — không so sánh trực tiếp.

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

### Kết quả retrain 2026-11-26 (group split 4195/524/525)

Detection — test 401 ảnh / 591 box:

| Model | mAP@0.5 | mAP@0.5:0.95 | So với bản cũ |
|---|---:|---:|---|
| YOLOv8n | **0.9058** | **0.7077** | tốt hơn (0.9030 / 0.7002) |
| YOLOv11s | **0.9069** | 0.6544 | mAP50 nhỉnh hơn; mAP50-95 thấp hơn (0.6859) |
| RetinaNet | **0.8082** | **0.6222** | tốt hơn rõ (0.6899 / 0.4887) |

OCR — test 525 crop:

| Model | Acc | CER | Quyết định |
|---|---:|---:|---|
| CRNN final cũ | **78.67%** | **0.0636** | giữ bản cũ |
| CRNN v2 mới | 55.81% | 0.1260 | không promote |
| VietOCR final cũ | **73.33%** | **0.0885** | giữ bản cũ |
| VietOCR clean mới | 49.14% | 0.1846 | không promote |
| **PARSeq fine-tune** | **85.33%** raw / 83.43% post | **0.0327** raw / 0.0431 post | giữ bản mới |

> CRNN/VietOCR mới train lại từ pretrained/backbone nhưng chưa warm-start từ checkpoint cũ,
> nên kém hơn. Muốn cải thiện cần fine-tune tiếp từ `crnn_final_best.pth` /
> `vietocr_final_best.pth` với LR thấp thay vì train lại từ đầu.

Benchmark end-to-end (30 ảnh; PaddleOCR chạy CPU):

| Tổ hợp | ms/ảnh |
|---|---:|
| RetinaNet + PARSeq | **680** |
| YOLOv8n + PARSeq | 958 |
| RetinaNet + CRNN | 1099 |
| YOLOv11s + PARSeq | 1123 |
| YOLOv8n + CRNN | 1574 |
| YOLOv11s + CRNN | 1769 |
| YOLOv11s + VietOCR | 4701 |
| YOLOv8n + PaddleOCR | ~37.500 |

> Fast path: pipeline chạy hướng 0° trước; nếu kết quả hợp lệ và confidence ≥ `OCR_FAST_CONF`
> (mặc định 0.88) thì trả ngay, chỉ thử 90/180/270 khi kết quả yếu. Trên mẫu test,
> YOLOv11s + PARSeq ~160 ms/ảnh và YOLOv11s + VietOCR ~550 ms/ảnh (warm).
> `/api/compare` mặc định bỏ PaddleOCR (CPU rất chậm); thêm `?include_paddleocr=true` nếu cần,
> và detector chỉ chạy 1 lần cho mỗi detector rồi tái dùng box cho các OCR.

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
- **Trang So sánh**: chạy tất cả tổ hợp detector×OCR sẵn sàng (3×3 = 9; thêm PARSeq khi có checkpoint)
- **Trang Lịch sử**: xem lại + export CSV

API tự chọn checkpoint mới nếu có; nếu chưa train xong sẽ dùng baseline `*_best_v1.pth`.
Sau khi train xong, **restart API** để nạp checkpoint mới:
`Get-Process python | Where-Object { $_.CommandLine -like '*uvicorn*' } | Stop-Process -Force`
rồi chạy lại `uvicorn api.main:app --reload --port 8000`.

## 📌 Dataset

- `dataset/detection_dataset/` — YOLO format, 1 class `license_plate` (train 3.216 / val 401 / test 401)
- `dataset/ocr_dataset/` — crop biển số, labels tab-separated `path\ttext` (train 4.195 / val 524 / test 525)
- Charset OCR: `0123456789ABCDEFGHKLMNPRSTUVXYZĐ` (32 kí tự)

> 2026-11-26: đã merge **1567 crop OCR + 1174 ảnh detection** từ `data_add_processed`.
> Chưa retrain.
>
> `dataset/ocr_dataset/labels/` hiện là **group split 80/10/10** theo source + text
> (train 4195 / val 524 / test 525 crop; overlap text/source = 0).
> Config OCR đã trỏ `labels/`; split cũ đã archive ngoài repo.
> Không dùng test mới để đánh giá checkpoint cũ.

> Split hiện tại đã group theo source + text; không còn text/source trùng giữa train/val/test.

### Thêm dữ liệu mới (`dataset/data_add`)

`data_add` không có label nên dùng pipeline pseudo-label + review tay:

```bash
# 1. Convert HEIC/JPG, rename xe_2852..., detect/crop, pseudo-label, split 80/10/10
python scripts/prepare_add_data.py

# 1b. (tùy chọn) phục hồi ảnh detector bỏ sót bằng TTA + 4 rotation
python scripts/recover_add_missing.py

# 1c. Crop tay các ảnh còn lại (nếu no_crop_images.csv còn dòng)
python scripts/manual_crop_add.py
python scripts/manual_crop_add.py --apply

# 1d. Hoặc dùng LabelImg để sửa/thêm box rồi cắt lại crop
#     Double-click label_auto.bat (menu) hoặc label_train/val/test.bat
#     Watcher tự chạy recrop sau khi label đổi; hoặc chạy tay:
python scripts/recrop_from_labels.py --changed --dry-run
python scripts/recrop_from_labels.py --changed

# 2. Review crop trước OCR (GOOD/BAD/UNSURE)
python scripts/build_crop_review.py
$env:CROP_REVIEW_DIR="results/review_crop"; $env:CROP_REVIEW_PORT="8503"; python scripts/crop_review_ui.py
# mở http://127.0.0.1:8503, review xong:
python scripts/apply_crop_review.py --apply

# 3. Review OCR
$env:OCR_REVIEW_DIR="results/review_add"; $env:OCR_REVIEW_PORT="8502"; python scripts/review_ui.py
# mở http://127.0.0.1:8502
```

Kết quả nằm riêng trong `dataset/data_add_processed/`:

- `detection/{images,labels}/{train,val,test}` + `data.yaml`
- `ocr/images/{train,val,test}`, `ocr/labels/{train,val,test}.txt`
- `source_stage/`, `det_stage/`, `ocr_stage/` (trung gian, có thể xoá sau khi kiểm tra)
- `manifest.csv`, `split_report.json`
- `no_crop_images.csv` (ảnh không detect được box), `recover_report.json` (nếu chạy bước 1b)
- `manual_apply_report.json`, `no_plate_confirmed.csv` (nếu crop tay bước 1c)

Review xong (KEEP/CORRECT/REJECT/UNSURE), apply:

```bash
# Dry-run trước
python scripts/apply_review_add.py

# Ghi thật (bắt buộc review hết; UNSURE bị loại khỏi label)
python scripts/apply_review_add.py --apply
```

Lưu ý:

- 54 ảnh JPG là frame của cùng một video/session → luôn nằm cùng split.
- Pseudo-label chỉ là gợi ý; **không dùng để train/eval nếu chưa review**.
- Apply tạo backup `ocr/labels/backup/<split>_<timestamp>.txt`; ảnh REJECT/UNSURE
  được move sang `ocr/skipped/review_rejected|review_unsure/<split>/`.
- Sau khi review, nên merge vào dataset chính rồi rebuild group split trước khi retrain.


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
