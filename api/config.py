"""Cấu hình chung cho API."""
from __future__ import annotations

from pathlib import Path

API_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = API_ROOT.parent

# Checkpoints & configs
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
CONFIGS_DIR = PROJECT_ROOT / "configs"

# Nơi lưu ảnh kết quả (serve tĩnh cho frontend)
RESULTS_DIR = PROJECT_ROOT / "results"
WEB_OUTPUT_DIR = RESULTS_DIR / "web"

# DB SQLite: để ngoài results/ để không bị mount tĩnh /results làm lộ dữ liệu.
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "history.db"

# Giới hạn upload (tránh OOM/zip bomb trên demo công khai)
MAX_IMAGE_BYTES = 10 * 1024 * 1024          # 10 MB
MAX_IMAGE_PIXELS = 25_000_000               # ~25 MP
MAX_ZIP_BYTES = 100 * 1024 * 1024           # 100 MB
MAX_ZIP_ENTRIES = 50
MAX_ZIP_UNCOMPRESSED = 250 * 1024 * 1024    # 250 MB

# Model manager: số model tối đa giữ trong VRAM cùng lúc (6GB VRAM)
MAX_DETECTORS_LOADED = 2
MAX_OCR_LOADED = 3   # đúng bộ 3 OCR của báo cáo

# Đăng kí mô hình: tên → (module, class, weights, config)
DETECTOR_REGISTRY = {
    "yolov8n_scratch": {
        "module": "src.detection.yolov8n.model",
        "cls": "YOLOv8nDetector",
        "weights": CHECKPOINTS_DIR / "detection" / "yolov8n_scratch_best.pt",
    },
    "yolov8n": {
        "module": "src.detection.yolov8n.model",
        "cls": "YOLOv8nDetector",
        "weights": CHECKPOINTS_DIR / "detection" / "yolov8n_best.pt",
    },
    "yolov11s": {
        "module": "src.detection.yolov11s.model",
        "cls": "YOLOv11sDetector",
        "weights": CHECKPOINTS_DIR / "detection" / "yolov11s_best.pt",
    },
}

OCR_REGISTRY = {
    "crnn": {
        "module": "src.ocr.crnn.model",
        "cls": "CRNNModel",
        "weights": CHECKPOINTS_DIR / "ocr" / "crnn_baseline_best.pth",
        "config": CONFIGS_DIR / "ocr" / "crnn_baseline.yaml",
    },
    "vietocr": {
        "module": "src.ocr.vietocr.model",
        "cls": "VietOCRModel",
        "weights": CHECKPOINTS_DIR / "ocr" / "vietocr_60ep_best.pth",
        "config": CONFIGS_DIR / "ocr" / "vietocr.yaml",
    },
    "parseq": {
        "module": "src.ocr.parseq.model",
        "cls": "PARSeqModel",
        "weights": CHECKPOINTS_DIR / "ocr" / "parseq_60ep_best.pth",
        "config": CONFIGS_DIR / "ocr" / "parseq.yaml",
    },
}
