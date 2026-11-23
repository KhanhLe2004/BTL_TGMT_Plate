"""Train VietOCR (fine-tune từ pretrained) — 80 epochs, early stopping theo val Accuracy.

Chạy:  python -m src.ocr.vietocr.train
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# Chống phân mảnh VRAM — đặt TRƯỚC khi import torch
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from src.evaluate.metrics import accuracy, cer
from src.ocr.vietocr.dataset import build_dataloader
from src.ocr.vietocr.early_stopping import EarlyStopping
from src.ocr.vietocr.model import (
    DEFAULT_CONFIG,
    VietOCRModel,
    build_model,
    download_pretrained,
    load_weights_strict_false,
)
from src.utils.common import PROJECT_ROOT, ensure_dir, load_yaml, set_seed
from src.utils.logger import setup_logger


@torch.no_grad()
def evaluate(model, vocab, loader, device: str) -> tuple[float, float]:
    """Val: Accuracy + CER bằng BATCH decode (nhanh gấp hàng chục lần)."""
    from vietocr.tool.translate import translate

    model.eval()
    all_preds, all_targets = [], []
    for images, _, _, _ in loader:
        images = images.to(device)
        sents, _ = translate(images, model, max_seq_length=12)
        texts = vocab.batch_decode(sents.tolist())
        all_preds.extend(texts)
    # Target theo đúng thứ tự dataset (shuffle=False)
    for _, text in loader.dataset.labels:
        all_targets.append(text)
    return accuracy(all_preds, all_targets), cer(all_preds, all_targets)


def plot_curves(history: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    epochs = history["epoch"]

    axes[0].plot(epochs, history["train_loss"], color="#C44E52")
    axes[0].set_title("Train loss (CE)")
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

    fig.suptitle("VietOCR — quá trình huấn luyện (80 epochs, early stopping)", fontweight="bold")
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

    # Pretrained tiếng Việt (nạp bỏ qua lớp khác shape → fine-tune lại)
    if cfg.get("pretrain"):
        pretrained = download_pretrained(cfg["pretrain"])
        load_weights_strict_false(model, pretrained, device)
        log.info("Đã nạp pretrained: %s", pretrained)

    img_size = (t_cfg["img_h"], t_cfg["img_w"])
    train_loader = build_dataloader(PROJECT_ROOT / d_cfg["train_labels"], vocab, img_size, t_cfg["batch"], t_cfg["workers"])
    val_loader = build_dataloader(PROJECT_ROOT / d_cfg["val_labels"], vocab, img_size, t_cfg["batch"], t_cfg["workers"], shuffle=False)
    log.info("Train: %d | Val: %d", len(train_loader.dataset), len(val_loader.dataset))

    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t_cfg["lr"], weight_decay=t_cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))
    stopper = EarlyStopping(patience=t_cfg["patience"])
    ckpt_path = PROJECT_ROOT / o_cfg["checkpoint"]
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    last_path = Path(str(ckpt_path).replace("_best", "_last"))

    history = {"epoch": [], "train_loss": [], "val_acc": [], "val_cer": []}
    start_epoch = 1
    if resume and last_path.exists():
        ckpt = torch.load(last_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])
        start_epoch = int(ckpt["epoch"]) + 1
        stopper.best = float(ckpt.get("best_metric", 0.0))
        stopper.best_epoch = int(ckpt.get("best_epoch", ckpt["epoch"]))
        stopper.counter = int(ckpt.get("counter", 0))
        history = ckpt.get("history", history)
        log.info("▶ Resume từ epoch %d | best CER=%.4f", start_epoch, 1.0 - stopper.best)

    for epoch in range(start_epoch, t_cfg["epochs"] + 1):
        model.train()
        t0 = time.perf_counter()
        loss_sum, n_batches = 0.0, 0

        for images, tgt_input, tgt_output, tgt_mask in train_loader:
            images = images.to(device)
            tgt_input = tgt_input.to(device)
            tgt_output = tgt_output.to(device)
            tgt_mask = tgt_mask.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", enabled=True):
                # vietocr model nhận tgt_input dạng (T, N) → transpose từ (N, T)
                outputs = model(images, tgt_input.T, tgt_key_padding_mask=tgt_mask)  # (B, T, V)
                loss = criterion(outputs.flatten(0, 1), tgt_output.flatten())

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), t_cfg.get("grad_clip", 1.0))
            scaler.step(optimizer)
            scaler.update()

            loss_sum += float(loss)
            n_batches += 1

        val_acc, val_cer = evaluate(model, vocab, val_loader, device)
        # Monitor CER (1 - CER: cao hơn = tốt hơn)
        improved = stopper(1.0 - val_cer, epoch)

        history["epoch"].append(epoch)
        history["train_loss"].append(loss_sum / n_batches)
        history["val_acc"].append(val_acc)
        history["val_cer"].append(val_cer)

        log.info(
            "Epoch %2d/%d | loss=%.4f | val Acc=%.4f CER=%.4f | best CER=%.4f | không cải thiện: %d/%d | %.1fs%s",
            epoch, t_cfg["epochs"], loss_sum / n_batches, val_acc, val_cer,
            1.0 - stopper.best, stopper.counter, stopper.patience,
            time.perf_counter() - t0, "  ★ BEST" if improved else "",
        )

        state = {
            "model": model.state_dict(),
            "epoch": epoch,
            "best_metric": stopper.best,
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

    log.info("=== XONG: best CER=%.4f (epoch %d) ===", 1.0 - stopper.best, stopper.best_epoch)
    log.info("Checkpoint: %s", ckpt_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="tiếp tục từ checkpoint last")
    args = parser.parse_args()
    main(resume=args.resume)
