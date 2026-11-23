"""Train RetinaNet (tự build) — 40 epochs, early stopping theo val mAP@0.5.

Chạy:  python -m src.detection.retinanet.train
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# Chống phân mảnh VRAM (WDDM laptop GPU) — phải đặt TRƯỚC khi import torch
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.detection.retinanet.dataset import build_dataloader, read_gt_boxes
from src.detection.retinanet.early_stopping import EarlyStopping
from src.detection.retinanet.model import DEFAULT_CONFIG, RetinaNet, RetinaNetDetector
from src.evaluate.metrics import compute_map
from src.utils.common import PROJECT_ROOT, ensure_dir, imread_unicode, load_yaml, set_seed
from src.utils.logger import setup_logger


def evaluate_val_map(model: RetinaNet, val_gts: dict, cfg: dict, device: str) -> float:
    """Tính mAP@0.5 trên tập val (conf thấp 0.05, giống đánh giá chuẩn)."""
    det = RetinaNetDetector(weights_path="", config_path=DEFAULT_CONFIG, device=device)
    det._model = model
    det.cfg = cfg
    det.img_size = cfg["train"]["imgsz"]

    preds, gts = [], []
    for fname, gt_boxes in val_gts.items():
        img_path = PROJECT_ROOT / "dataset" / "detection_dataset" / "images" / "val" / fname
        image = imread_unicode(img_path)
        preds.append(det.detect(image, conf_thresh=0.05))
        gts.append(gt_boxes)
    return compute_map(preds, gts, iou_thresh=0.5, conf_thresh=0.05)["mAP"]


def plot_curves(history: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = history["epoch"]

    axes[0].plot(epochs, history["train_cls"], label="Focal loss (cls)", color="#4C72B0")
    axes[0].plot(epochs, history["train_box"], label="Smooth L1 (box)", color="#DD8452")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Train losses — RetinaNet")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["val_map"], marker="o", color="#55A868")
    axes[1].axhline(y=max(history["val_map"]), color="green", linestyle="--", alpha=0.5)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mAP@0.5")
    axes[1].set_title(f"Val mAP@0.5 — best={max(history['val_map']):.4f}")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main(resume: bool = False) -> None:
    cfg = load_yaml(DEFAULT_CONFIG)
    t_cfg, o_cfg = cfg["train"], cfg["output"]
    set_seed(int(t_cfg.get("seed", 42)))

    device = t_cfg["device"] if torch.cuda.is_available() else "cpu"
    log_dir = ensure_dir(PROJECT_ROOT / o_cfg["log_dir"])
    log = setup_logger("retinanet.train", log_file=log_dir / "train.log")
    log.info("Device: %s (%s)", device, torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU")

    # ---------------- Data ----------------
    train_loader = build_dataloader("train", t_cfg["imgsz"], t_cfg["batch"], t_cfg["workers"])
    val_gts = read_gt_boxes("val")
    log.info("Train: %d ảnh | Val: %d ảnh", len(train_loader.dataset), len(val_gts))

    # ---------------- Model ----------------
    model = RetinaNet.from_config(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    log.info("RetinaNet: %.2fM tham số", n_params)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=t_cfg["lr"], weight_decay=t_cfg["weight_decay"]
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))
    stopper = EarlyStopping(patience=t_cfg["patience"])
    ckpt_path = PROJECT_ROOT / o_cfg["checkpoint"]
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    last_path = Path(str(ckpt_path).replace("_best", "_last"))

    history = {"epoch": [], "train_cls": [], "train_box": [], "val_map": []}
    start_epoch = 1

    # ---------------- Resume (nếu có checkpoint last) ----------------
    if resume and last_path.exists():
        ckpt = torch.load(last_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])
        start_epoch = int(ckpt["epoch"]) + 1
        stopper.best = float(ckpt.get("best_map", 0.0))
        stopper.best_epoch = int(ckpt.get("best_epoch", ckpt["epoch"]))
        stopper.counter = int(ckpt.get("counter", 0))
        history = ckpt.get("history", history)
        log.info("▶ Resume từ epoch %d | best mAP=%.4f (epoch %d) | counter=%d",
                 start_epoch, stopper.best, stopper.best_epoch, stopper.counter)

    if start_epoch > t_cfg["epochs"]:
        log.warning(
            "Checkpoint last đã ở epoch %d >= epochs=%d — không còn epoch để train. "
            "Tăng epochs trong config hoặc xoá checkpoints/detection/retinanet_last.pth.",
            start_epoch - 1, t_cfg["epochs"],
        )
        return

    # ---------------- Train loop ----------------
    for epoch in range(start_epoch, t_cfg["epochs"] + 1):
        model.train()
        t0 = time.perf_counter()
        cls_sum = box_sum = 0.0
        n_batches = 0

        for images, targets in train_loader:
            images = images.to(device)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", enabled=True):
                cls_loss, box_loss = model(images, targets)
                loss = cls_loss + box_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            cls_sum += float(cls_loss)
            box_sum += float(box_loss)
            n_batches += 1

        train_time = time.perf_counter() - t0
        cls_avg, box_avg = cls_sum / n_batches, box_sum / n_batches

        # ---------------- Validation (mAP@0.5) ----------------
        model.eval()
        with torch.no_grad():
            val_map = evaluate_val_map(model, val_gts, cfg, device)

        improved = stopper(val_map, epoch)
        history["epoch"].append(epoch)
        history["train_cls"].append(cls_avg)
        history["train_box"].append(box_avg)
        history["val_map"].append(val_map)

        log.info(
            "Epoch %2d/%d | cls=%.4f box=%.4f | val mAP@0.5=%.4f | %s | %.1fs%s",
            epoch, t_cfg["epochs"], cls_avg, box_avg, val_map, stopper.state,
            train_time, "  ★ BEST" if improved else "",
        )

        # Lưu checkpoint: best + last (kèm trạng thái early stopping + history để resume)
        state = {
            "model": model.state_dict(),
            "epoch": epoch,
            "best_map": stopper.best,
            "best_epoch": stopper.best_epoch,
            "counter": stopper.counter,
            "history": history,
            "config": cfg,
        }
        torch.save(state, last_path)
        if improved:
            torch.save(state, ckpt_path)

        plot_curves(history, log_dir / "curves.png")

        if stopper.early_stop:
            log.info("⏹ Early stopping tại epoch %d (patience=%d)", epoch, t_cfg["patience"])
            break

    log.info("=== XONG: best mAP@0.5=%.4f tại epoch %d ===", stopper.best, stopper.best_epoch)
    log.info("Checkpoint: %s", ckpt_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="tiếp tục từ checkpoint last")
    args = parser.parse_args()
    main(resume=args.resume)
