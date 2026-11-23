"""Quản lý model trên web: lazy-load + cache LRU (giới hạn VRAM 6GB)."""
from __future__ import annotations

import importlib
import threading
from collections import OrderedDict

from api.config import DETECTOR_REGISTRY, MAX_DETECTORS_LOADED, MAX_OCR_LOADED, OCR_REGISTRY
from src.utils.logger import get_logger

log = get_logger(__name__)


def _instantiate(registry: dict, name: str) -> object:
    spec = registry[name]
    module = importlib.import_module(spec["module"])
    cls = getattr(module, spec["cls"])
    if spec.get("weights"):
        kwargs = {"weights_path": str(spec["weights"])}
    else:
        kwargs = {"weights_path": None}
    if spec.get("config"):
        kwargs["config_path"] = str(spec["config"])
    return cls(**kwargs)


class _LruPool:
    """Pool model với cơ chế evict LRU."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._items: OrderedDict[str, object] = OrderedDict()
        self._lock = threading.Lock()
        self._load_lock = threading.Lock()

    def get(self, name: str, registry: dict) -> object:
        with self._lock:
            if name in self._items:
                self._items.move_to_end(name)
                return self._items[name]

        # Chỉ 1 thread được load 1 model tại một thời điểm; re-check sau khi
        # lấy lock để hai request đồng thời không load trùng model.
        with self._load_lock:
            with self._lock:
                if name in self._items:
                    self._items.move_to_end(name)
                    return self._items[name]
            model = _instantiate(registry, name)
            model.load()
            with self._lock:
                self._items[name] = model
                while len(self._items) > self.capacity:
                    evict_name, evict_model = self._items.popitem(last=False)
                    log.info("Evict %s (LRU) để giải phóng VRAM", evict_name)
                    try:
                        evict_model.unload()
                    except Exception:
                        pass
            return model

    def unload_all(self) -> None:
        with self._lock:
            for name, model in list(self._items.items()):
                try:
                    model.unload()
                except Exception:
                    pass
            self._items.clear()

    def loaded(self) -> list[str]:
        with self._lock:
            return list(self._items.keys())


class ModelManager:
    """Singleton quản lý detectors + OCRs."""

    _instance: "ModelManager | None" = None

    def __new__(cls) -> "ModelManager":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._init()
        return cls._instance

    def _init(self) -> None:
        self.detector_pool = _LruPool(MAX_DETECTORS_LOADED)
        self.ocr_pool = _LruPool(MAX_OCR_LOADED)
        # Serialize inference để LRU không unload model đang được request khác dùng.
        self.inference_lock = threading.RLock()

    # ---------- API ----------
    def get_detector(self, name: str):
        if name not in DETECTOR_REGISTRY:
            raise KeyError(f"Detector không tồn tại: {name}")
        weights = DETECTOR_REGISTRY[name].get("weights")
        if weights and not weights.exists():
            raise FileNotFoundError(
                f"Chưa có checkpoint cho {name}. Train: python training/train_detection.py --model {name}"
            )
        return self.detector_pool.get(name, DETECTOR_REGISTRY)

    def get_ocr(self, name: str):
        if name not in OCR_REGISTRY:
            raise KeyError(f"OCR không tồn tại: {name}")
        weights = OCR_REGISTRY[name].get("weights")
        if weights and not weights.exists():
            raise FileNotFoundError(
                f"Chưa có checkpoint cho {name}. Train: python training/train_ocr_{name}.py"
            )
        return self.ocr_pool.get(name, OCR_REGISTRY)

    def available_detectors(self) -> list[dict]:
        out = []
        for name, spec in DETECTOR_REGISTRY.items():
            weights = spec.get("weights")
            ready = weights is None or weights.exists()
            out.append({"name": name, "ready": ready, "loaded": name in self.detector_pool.loaded()})
        return out

    def available_ocrs(self) -> list[dict]:
        out = []
        for name, spec in OCR_REGISTRY.items():
            weights = spec.get("weights")
            ready = weights is None or weights.exists()
            out.append({"name": name, "ready": ready, "loaded": name in self.ocr_pool.loaded()})
        return out

    def shutdown(self) -> None:
        self.detector_pool.unload_all()
        self.ocr_pool.unload_all()


# Singleton toàn cục
model_manager = ModelManager()
