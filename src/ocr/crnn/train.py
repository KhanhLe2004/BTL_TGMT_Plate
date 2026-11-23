"""Train CRNN (tự build) — 120 epochs, early stopping theo val Accuracy (bù CER).

Chạy:  python -m src.ocr.crnn.train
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
from src.ocr.crnn.dataset import build_dataloader
from src.ocr.crnn.early_stopping import EarlyStopping
from src.ocr.crnn.model import CRNN, DEFAULT_CONFIG
from src.utils.common import PROJECT_ROOT, ensure_dir, load_yaml, set_seed
from src.utils.logger import setup_logger

BLANK_IDX = 0


@torch.no_grad()
def evaluate(model: CRNN, loader, device: str) -> tuple[float, float]:
    """Đánh giá val: Accuracy (exact match) + CER."""
    model.eval()
    all_preds, all_targets = [], []
    for images, targets, lengths in loader:
        images = images.to(device)
        logits = model(images)  # (T, B, C)
        preds, _ = model.greedy_decode(logits)
        for i, t in enumerate(targets):
            text = "".join(model.charset[j - 1] for j in t[: lengths[i]].tolist() if j > 0)
            all_preds.append(preds[i])
            all_targets.append(text)
    return accuracy(all_preds, all_targets), cer(all_preds, all_targets)


def plot_curves(history: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    epochs = history["epoch"]

    axes[0].plot(epochs, history["train_loss"], color="#C44E52")
    axes[0].set_title("Train loss (CTC)")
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

    fig.suptitle("CRNN — quá trình huấn luyện (120 epochs, early stopping)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main(resume: bool = False) -> None:
    cfg = load_yaml(DEFAULT_CONFIG)
    m_cfg, t_cfg, o_cfg, d_cfg = cfg["model"], cfg["train"], cfg["output"], cfg["data"]
    charset = cfg["charset"]
    set_seed(int(t_cfg.get("seed", 42)))

    device = t_cfg["device"] if torch.cuda.is_available() else "cpu"
    log_dir = ensure_dir(PROJECT_ROOT / o_cfg["log_dir"])
    log = setup_logger("crnn.train", log_file=log_dir / "train.log")
    log.info("Device: %s | Charset (%d kí tự): %s", device, len(charset), charset)

    img_size = (m_cfg["img_h"], m_cfg["img_w"])
    train_loader = build_dataloader(PROJECT_ROOT / d_cfg["train_labels"], charset, img_size, t_cfg["batch"], t_cfg["workers"], augment=True)
    val_loader = build_dataloader(PROJECT_ROOT / d_cfg["val_labels"], charset, img_size, t_cfg["batch"], t_cfg["workers"], shuffle=False)
    log.info("Train: %d | Val: %d", len(train_loader.dataset), len(val_loader.dataset))

    model = CRNN(charset=charset, hidden=m_cfg["hidden"], num_lstm_layers=m_cfg["num_lstm_layers"]).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    log.info("CRNN: %.2fM tham số", n_params)

    ctc_loss = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=t_cfg["lr"], weight_decay=t_cfg["weight_decay"])
    # Cosine annealing giúp thoát collapse và hội tụ mượt
    scheduler = None
    if t_cfg.get("scheduler") == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_cfg["epochs"], eta_min=1e-5)
    # KHÔNG dùng AMP cho CTC: fp16 làm log_probs mất ổn định → model dễ collapse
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

    T = img_size[1] // 4  # chiều dài chuỗi logits (W=128 → T=32)

    for epoch in range(start_epoch, t_cfg["epochs"] + 1):
        model.train()
        t0 = time.perf_counter()
        loss_sum, n_batches = 0.0, 0

        for images, targets, lengths in train_loader:
            images = images.to(device)
            targets = targets.to(device)
            lengths = lengths.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)  # (T, B, C)
            log_probs = logits.log_softmax(dim=-1)
            input_lengths = torch.full((images.shape[0],), T, dtype=torch.long, device=device)
            loss = ctc_loss(log_probs, targets[:, : lengths.max()], input_lengths, lengths)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t_cfg.get("grad_clip", 5.0))
            optimizer.step()

            loss_sum += float(loss)
            n_batches += 1

        if scheduler is not None:
            scheduler.step()

        val_acc, val_cer = evaluate(model, val_loader, device)
        # Monitor CER (1 - CER: cao hơn = tốt hơn) — exact-match Acc còn = 0 rất lâu
        # ở giai đoạn đầu nên không dùng làm tiêu chí early stopping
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
