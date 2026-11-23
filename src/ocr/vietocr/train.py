"""Train VietOCR (fine-tune) — clean preprocessing + augmentation + maxconf eval.

Chạy:
    python -m src.ocr.vietocr.train
    python -m src.ocr.vietocr.train --resume

Khác bản cũ:
  - KHÔNG deskew.
  - Train với augmentation mạnh, layout 2 dòng ngẫu nhiên (model đọc được cả
    ảnh nguyên bản và ảnh hstack).
  - Val sạch: đánh giá max-confidence trên cả 2 layout (đúng như inference).
  - Label smoothing, OneCycleLR, lưu optimizer/scheduler để resume.
  - Checkpoint mới: vietocr_clean_best.pth / vietocr_clean_last.pth — không
    ghi đè checkpoint cũ.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# Chống phân mảnh VRAM — đặt TRƯỚC khi import torch
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import hashlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from src.evaluate.metrics import accuracy, cer
from src.ocr.vietocr.dataset import build_dataloader
from src.ocr.vietocr.early_stopping import EarlyStopping
from src.ocr.vietocr.model import (
    DEFAULT_CONFIG,
    build_model,
    download_pretrained,
    load_weights_strict_false,
)
from src.utils.common import PROJECT_ROOT, ensure_dir, load_yaml, set_seed
from src.utils.logger import setup_logger


def _hash_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


@torch.no_grad()
def _run_loader(model, vocab, loader, device: str) -> tuple[list[str], list[float]]:
    """Chạy translate theo batch cho 1 layout, trả text + confidence trung bình."""
    from vietocr.tool.translate import translate

    model.eval()
    texts: list[str] = []
    probs: list[float] = []
    for images, _, _, _ in loader:
        images = images.to(device)
        sents, ps = translate(images, model, max_seq_length=16)
        texts.extend(vocab.batch_decode(sents.tolist()))
        for x in ps:
            x = float(x)
            probs.append(x if np.isfinite(x) else 0.0)
    return texts, probs


@torch.no_grad()
def evaluate(model, vocab, loader_none, loader_split, device: str) -> tuple[float, float, float]:
    """Val: max-confidence trên 2 layout. Trả (accuracy, CER, mean_conf)."""
    t0, p0 = _run_loader(model, vocab, loader_none, device)
    t1, p1 = _run_loader(model, vocab, loader_split, device)
    if len(t0) != len(t1):
        raise RuntimeError(f"Layout loaders lệch số mẫu: {len(t0)} vs {len(t1)}")
    preds = [a if pa >= pb else b for a, b, pa, pb in zip(t0, t1, p0, p1)]
    confs = [max(a, b) for a, b in zip(p0, p1)]
    targets = [t for _, t in loader_none.dataset.labels]
    return accuracy(preds, targets), cer(preds, targets), sum(confs) / len(confs)


def plot_curves(history: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    epochs = history["epoch"]

    axes[0].plot(epochs, history["train_loss"], color="#C44E52")
    axes[0].set_title("Train loss (CE + label smoothing)")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["val_acc"], marker="o", color="#55A868")
    axes[1].set_title(f"Val Accuracy — best={max(history['val_acc']):.4f}")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, history["val_cer"], marker="s", color="#4C72B0")
    axes[2].set_title(f"Val CER — best={min(history['val_cer']):.4f}")
    axes[2].set_xlabel("Epoch")
    axes[2].grid(alpha=0.3)

    fig.suptitle("VietOCR — clean preprocessing + augmentation + maxconf", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main(resume: bool = False) -> None:
    cfg = load_yaml(DEFAULT_CONFIG)
    t_cfg, o_cfg, d_cfg = cfg["train"], cfg["output"], cfg["data"]
    set_seed(int(t_cfg.get("seed", 42)))

    device = t_cfg["device"] if torch.cuda.is_available() else "cpu"
    log_dir = ensure_dir(PROJECT_ROOT / o_cfg["log_dir"])
    log = setup_logger("vietocr.train", log_file=log_dir / "train.log")
    log.info("Device: %s | Vocab (%d kí tự): %s", device, len(cfg["vocab"]), cfg["vocab"])

    model, vocab = build_model(cfg, device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    log.info("VietOCR: %.2fM tham số", n_params)

    # Ưu tiên checkpoint biển đã fine-tune (32 vocab) để tiếp tục học;
    # nếu không có mới nạp pretrained tiếng Việt (bỏ head do khác vocab).
    init_path = cfg.get("init_checkpoint")
    init_used = False
    if init_path:
        init_file = Path(init_path)
        if not init_file.is_absolute():
            init_file = PROJECT_ROOT / init_file
        if init_file.exists():
            init_ckpt = torch.load(init_file, map_location="cpu", weights_only=True)
            model.load_state_dict(init_ckpt["model"])
            log.info("▶ Tiếp tục từ checkpoint biển: %s", init_file)
            init_used = True
    if not init_used and cfg.get("pretrain"):
        pretrained = download_pretrained(cfg["pretrain"])
        load_weights_strict_false(model, pretrained, device)
        log.info("Đã nạp pretrained: %s", pretrained)

    img_size = (int(t_cfg["img_h"]), int(t_cfg["img_w"]))
    train_loader = build_dataloader(
        PROJECT_ROOT / d_cfg["train_labels"], vocab, img_size, t_cfg["batch"],
        t_cfg["workers"], shuffle=True, augment=True, layout="auto",
        strength=t_cfg.get("aug_strength", "normal"),
    )
    val_none = build_dataloader(
        PROJECT_ROOT / d_cfg["val_labels"], vocab, img_size, t_cfg["batch"],
        t_cfg["workers"], shuffle=False, augment=False, layout="none",
    )
    val_split = build_dataloader(
        PROJECT_ROOT / d_cfg["val_labels"], vocab, img_size, t_cfg["batch"],
        t_cfg["workers"], shuffle=False, augment=False, layout="split",
    )
    log.info("Train: %d | Val: %d | img=%dx%d", len(train_loader.dataset), len(val_none.dataset), img_size[1], img_size[0])

    cnn_params = [p for n, p in model.named_parameters() if n.startswith("cnn.")]
    other_params = [p for n, p in model.named_parameters() if not n.startswith("cnn.")]
    base_lr = float(t_cfg["lr"])
    cnn_lr = base_lr * float(t_cfg.get("cnn_lr_scale", 0.1))
    optimizer = torch.optim.AdamW(
        [
            {"params": cnn_params, "lr": cnn_lr},
            {"params": other_params, "lr": base_lr},
        ],
        weight_decay=float(t_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[cnn_lr, base_lr],
        epochs=int(t_cfg["epochs"]),
        steps_per_epoch=len(train_loader),
        pct_start=float(t_cfg.get("pct_start", 0.1)),
        div_factor=10.0,
        final_div_factor=100.0,
    )
    criterion = nn.CrossEntropyLoss(
        ignore_index=vocab.pad, label_smoothing=float(t_cfg.get("label_smoothing", 0.1))
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))
    stopper = EarlyStopping(patience=int(t_cfg["patience"]))
    ckpt_path = PROJECT_ROOT / o_cfg["checkpoint"]
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    last_path = Path(str(ckpt_path).replace("_best", "_last"))

    history = {"epoch": [], "train_loss": [], "val_acc": [], "val_cer": [], "val_conf": []}
    start_epoch = 1
    if resume and last_path.exists():
        ckpt = torch.load(last_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        stopper.best = float(ckpt.get("best_metric", 0.0))
        stopper.best_epoch = int(ckpt.get("best_epoch", ckpt["epoch"]))
        stopper.counter = int(ckpt.get("counter", 0))
        history = ckpt.get("history", history)
        log.info("▶ Resume từ epoch %d | best Acc=%.4f", start_epoch, stopper.best)

    split_hash = _hash_file(PROJECT_ROOT / d_cfg["train_labels"])

    # Đánh giá checkpoint khởi tạo trên đúng img_size mới để best checkpoint
    # không bị ghi đè bởi epoch đầu tệ hơn.
    if not resume:
        init_acc, init_cer, init_conf = evaluate(model, vocab, val_none, val_split, device)
        stopper.best = init_acc
        stopper.best_epoch = 0
        log.info(
            "Init eval @%dx%d: Acc=%.4f CER=%.4f conf=%.3f",
            img_size[1], img_size[0], init_acc, init_cer, init_conf,
        )
        # Lưu checkpoint khởi tạo làm mốc best — nếu train không cải thiện,
        # wrapper vẫn dùng được model ban đầu thay vì epoch đầu tệ hơn.
        torch.save(
            {
                "model": model.state_dict(),
                "epoch": 0,
                "best_metric": init_acc,
                "best_epoch": 0,
                "counter": 0,
                "history": history,
                "config": cfg,
                "split_hash": split_hash,
            },
            ckpt_path,
        )

    freeze_epochs = int(t_cfg.get("freeze_cnn_epochs", 0))
    for epoch in range(start_epoch, int(t_cfg["epochs"]) + 1):
        model.train()
        if epoch <= freeze_epochs:
            for param in model.cnn.parameters():
                param.requires_grad = False
            model.cnn.eval()
        else:
            for param in model.cnn.parameters():
                param.requires_grad = True

        t0 = time.perf_counter()
        loss_sum, n_batches = 0.0, 0

        for images, tgt_input, tgt_output, tgt_mask in train_loader:
            images = images.to(device, non_blocking=True)
            tgt_input = tgt_input.to(device, non_blocking=True)
            tgt_output = tgt_output.to(device, non_blocking=True)
            tgt_mask = tgt_mask.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda" if device.startswith("cuda") else "cpu",
                enabled=device.startswith("cuda"),
            ):
                # vietocr model nhận tgt_input dạng (T, N)
                outputs = model(images, tgt_input.T, tgt_key_padding_mask=tgt_mask)
                loss = criterion(outputs.flatten(0, 1), tgt_output.flatten())

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(t_cfg.get("grad_clip", 1.0)))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            loss_sum += float(loss.detach())
            n_batches += 1

        val_acc, val_cer, val_conf = evaluate(model, vocab, val_none, val_split, device)
        # Chọn checkpoint theo EXACT ACCURACY (metric người dùng quan tâm);
        # CER vẫn được log để theo dõi mức độ lỗi ký tự.
        improved = stopper(val_acc, epoch)

        history["epoch"].append(epoch)
        history["train_loss"].append(loss_sum / max(n_batches, 1))
        history["val_acc"].append(val_acc)
        history["val_cer"].append(val_cer)
        history["val_conf"].append(val_conf)

        log.info(
            "Epoch %2d/%d | loss=%.4f | val Acc=%.4f CER=%.4f conf=%.3f | best Acc=%.4f | "
            "không cải thiện: %d/%d | %.1fs%s",
            epoch, int(t_cfg["epochs"]), loss_sum / max(n_batches, 1), val_acc, val_cer, val_conf,
            stopper.best, stopper.counter, stopper.patience,
            time.perf_counter() - t0, "  ★ BEST" if improved else "",
        )

        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_metric": stopper.best,
            "best_epoch": stopper.best_epoch,
            "counter": stopper.counter,
            "history": history,
            "config": cfg,
            "split_hash": split_hash,
        }
        torch.save(state, last_path)
        if improved:
            torch.save(state, ckpt_path)

        plot_curves(history, log_dir / "curves.png")

        if stopper.early_stop:
            log.info("⏹ Early stopping tại epoch %d (patience=%d)", epoch, t_cfg["patience"])
            break

    log.info("=== XONG: best Acc=%.4f (epoch %d) ===", stopper.best, stopper.best_epoch)
    log.info("Checkpoint: %s", ckpt_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="tiếp tục từ checkpoint last")
    args = parser.parse_args()
    main(resume=args.resume)
