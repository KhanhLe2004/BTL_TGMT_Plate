"""Logic chung cho các detector chạy bằng engine Ultralytics (YOLOv8n, YOLOv11s).

Mỗi model có thư mục riêng (yolov8n/, yolov11s/) chứa 5 file đối xứng với OCR;
phần logic dùng chung đặt tại đây.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.detection.base import BaseDetector, Box
from src.utils.common import PROJECT_ROOT, load_yaml
from src.utils.logger import get_logger

log = get_logger(__name__)


# ============================================================
# 1. MODEL — wrapper quanh Ultralytics YOLO
# ============================================================
class YoloDetectorBase(BaseDetector):
    """Detector dùng engine Ultralytics. Lớp con chỉ cần đặt `name`."""

    name = "yolo"

    def load(self) -> None:
        from ultralytics import YOLO

        self._model = YOLO(self.weights_path)
        log.info("[%s] Đã nạp weights: %s", self.name, self.weights_path)

    def detect(self, image: np.ndarray, conf_thresh: float = 0.25) -> list[Box]:
        if not hasattr(self, "_model"):
            self.load()
        results = self._model.predict(
            source=image,
            conf=conf_thresh,
            device=self.device,
            verbose=False,
        )
        boxes: list[Box] = []
        for r in results:
            if r.boxes is None:
                continue
            for b in r.boxes:
                xyxy = b.xyxy[0].cpu().numpy()
                boxes.append(
                    Box(
                        float(xyxy[0]),
                        float(xyxy[1]),
                        float(xyxy[2]),
                        float(xyxy[3]),
                        confidence=float(b.conf[0]),
                        cls_id=int(b.cls[0]),
                    )
                )
        return boxes

    def unload(self) -> None:
        if hasattr(self, "_model"):
            del self._model
        import gc

        gc.collect()


# ============================================================
# 2. DATASET — kiểm tra data.yaml & thống kê split
# ============================================================
def validate_dataset(config_path: str | Path) -> Path:
    """Kiểm tra dataset detection, trả về đường dẫn data.yaml đã resolve."""
    config_path = Path(config_path)
    cfg = load_yaml(config_path)
    data_yaml = (config_path.parent / cfg["data"]).resolve()
    data_cfg = load_yaml(data_yaml)
    dataset_root = (data_yaml.parent / data_cfg["path"]).resolve()

    log.info("Dataset detection: %s", dataset_root)
    for split in ("train", "val", "test"):
        img_dir = dataset_root / data_cfg[split] if split in data_cfg else None
        lbl_dir = (dataset_root / "labels" / split) if img_dir else None
        if img_dir is None or not img_dir.exists():
            log.warning("  %-5s: KHÔNG TỒN TẠI %s", split, img_dir)
            continue
        n_img = len(list(img_dir.glob("*.jpg"))) + len(list(img_dir.glob("*.png")))
        n_lbl = len(list(lbl_dir.glob("*.txt"))) - 1 if lbl_dir.exists() else 0  # trừ classes.txt
        log.info("  %-5s: %d ảnh, %d file nhãn", split, n_img, n_lbl)

    log.info("Classes: %s", data_cfg.get("names"))
    return data_yaml


# ============================================================
# 3. EARLY STOPPING — theo dõi mAP@0.5 từng epoch (Ultralytics callback)
# ============================================================
class BestMapTracker:
    """Callback theo dõi mAP@0.5 trên tập val.

    Ultralytics đã có `patience` để tự dừng; callback này ghi log rõ ràng
    epoch đạt best và số epoch không cải thiện — phục vụ biểu đồ báo cáo.
    """

    def __init__(self, patience: int = 10) -> None:
        self.patience = patience
        self.best_map = -1.0
        self.best_epoch = -1
        self.last_improve = -1
        self.stopped_epoch = -1

    def on_fit_epoch_end(self, trainer) -> None:
        metrics = getattr(trainer, "metrics", {}) or {}
        m = metrics.get("metrics/mAP50(B)", None)
        if m is None:
            return
        epoch = trainer.epoch
        if m > self.best_map + 1e-6:
            self.best_map = m
            self.best_epoch = epoch
            self.last_improve = epoch
        no_improve = epoch - self.last_improve
        log.info(
            "Epoch %3d | mAP@0.5=%.4f | best=%.4f (epoch %d) | không cải thiện: %d/%d",
            epoch, m, self.best_map, self.best_epoch, no_improve, self.patience,
        )

    def on_train_end(self, trainer) -> None:
        if trainer.epoch is not None:
            self.stopped_epoch = trainer.epoch
        log.info(
            "Kết thúc train: best mAP@0.5=%.4f tại epoch %d (dừng sớm tại epoch %d)",
            self.best_map, self.best_epoch, self.stopped_epoch,
        )


def _make_abs_data_yaml(data_yaml: Path) -> Path:
    """Ultralytics resolve `path` theo CWD → sinh bản copy có path TUYỆT ĐỐI."""
    import yaml

    data_cfg = load_yaml(data_yaml)
    dataset_root = (data_yaml.parent / data_cfg["path"]).resolve()
    tmp = PROJECT_ROOT / "results" / "tmp" / f"data_{data_yaml.stem}.yaml"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    abs_cfg = {k: v for k, v in data_cfg.items() if k != "path"}
    abs_cfg["path"] = str(dataset_root)
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.safe_dump(abs_cfg, f, allow_unicode=True)
    return tmp


# ============================================================
# 4. TRAIN — đọc config yaml → chạy engine → copy best weights
# ============================================================
def train_from_config(config_path: str | Path) -> Path:
    """Train model theo file config (xem configs/detection/*.yaml).

    Returns: đường dẫn file best.pt đã copy vào checkpoints/detection/.
    """
    import os
    from shutil import copyfile

    # Chống phân mảnh VRAM (quan trọng với WDDM/laptop GPU)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    from ultralytics import YOLO

    config_path = Path(config_path)
    cfg = load_yaml(config_path)
    m_cfg, t_cfg = cfg["model"], cfg["train"]

    data_yaml = validate_dataset(config_path)
    data_yaml = _make_abs_data_yaml(data_yaml)

    project = PROJECT_ROOT / cfg["output"]["project"]
    name = cfg["output"]["name"]

    model = YOLO(m_cfg["weights"])

    args: dict = {k: v for k, v in t_cfg.items() if k != "augment"}
    args.update(
        data=str(data_yaml),
        project=str(project),
        name=name,
        exist_ok=True,  # ghi đè log cũ (tránh sinh yolov8n-2, -3...)
    )
    # Augmentation (nếu có cấu hình riêng, không phải 'default')
    if "augment" in cfg and cfg["augment"] != "default":
        args["augment"] = True
        args.update(cfg["augment"])

    tracker = BestMapTracker(patience=t_cfg.get("patience", 10))
    model.add_callback("on_fit_epoch_end", tracker.on_fit_epoch_end)
    model.add_callback("on_train_end", tracker.on_train_end)

    log.info("=== Train %s | epochs=%d | patience=%d | batch=%d ===",
             m_cfg["name"], t_cfg["epochs"], t_cfg.get("patience", 10), t_cfg["batch"])
    model.train(**args)

    # Copy best weights sang checkpoints/
    best_src = project / name / "weights" / "best.pt"
    best_dst = PROJECT_ROOT / "checkpoints" / "detection" / f"{m_cfg['name']}_best.pt"
    best_dst.parent.mkdir(parents=True, exist_ok=True)
    if best_src.exists():
        copyfile(best_src, best_dst)
        log.info("Best weights → %s", best_dst)
    else:
        log.warning("Không tìm thấy %s", best_src)
    return best_dst
