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

# DB SQLite
DB_PATH = PROJECT_ROOT / "results" / "history.db"

# Model manager: số model tối đa giữ trong VRAM cùng lúc (6GB VRAM)
MAX_DETECTORS_LOADED = 2
MAX_OCR_LOADED = 2

# Đăng kí mô hình: tên → (module, class, weights, config)
DETECTOR_REGISTRY = {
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
    "retinanet": {
        "module": "src.detection.retinanet.model",
        "cls": "RetinaNetDetector",
        "weights": CHECKPOINTS_DIR / "detection" / "retinanet_best.pth",
        "config": CONFIGS_DIR / "detection" / "retinanet.yaml",
    },
}

OCR_REGISTRY = {
    "paddleocr": {
        "module": "src.ocr.paddleocr_model",
        "cls": "PaddleOCRModel",
        "weights": None,  # baseline zero-shot
        "config": CONFIGS_DIR / "ocr" / "paddleocr.yaml",
    },
    "crnn": {
        "module": "src.ocr.crnn.model",
        "cls": "CRNNModel",
        "weights": CHECKPOINTS_DIR / "ocr" / "crnn_best.pth",
        "config": CONFIGS_DIR / "ocr" / "crnn.yaml",
    },
    "vietocr": {
        "module": "src.ocr.vietocr.model",
        "cls": "VietOCRModel",
        "weights": CHECKPOINTS_DIR / "ocr" / "vietocr_best.pth",
        "config": CONFIGS_DIR / "ocr" / "vietocr.yaml",
    },
}
