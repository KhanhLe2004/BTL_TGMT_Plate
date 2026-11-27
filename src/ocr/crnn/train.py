"""Train CRNN — 2 chế độ backbone:
  - `custom`: CNN tự build (kiến trúc cũ).
  - `vgg19_bn`: VGG19-BN pretrained (từ checkpoint VietOCR) + BiLSTM + CTC.

Chạy:
    python -m src.ocr.crnn.train
    python -m src.ocr.crnn.train --resume

Sửa so với bản cũ:
  - KHÔNG deskew.
  - Augmentation mạnh, RGB input cho VGG backbone.
  - `input_lengths` lấy từ logits.shape[0] (hỗ trợ width thay đổi).
  - OneCycleLR, lưu optimizer/scheduler, checkpoint theo config (baseline).
  - Val sạch, không bị ảnh hưởng deskew.
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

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
from src.ocr.crnn.model import CRNN, DEFAULT_CONFIG, VGGCRNN
from src.utils.common import PROJECT_ROOT, ensure_dir, load_yaml, set_seed
from src.utils.logger import setup_logger

BLANK_IDX = 0


def _hash_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def build_crnn(cfg: dict, device: str):
    m_cfg = cfg["model"]
    charset = cfg["charset"]
    backbone = str(m_cfg.get("backbone", "custom")).lower()
    if backbone in ("vgg19_bn", "vgg19", "vgg"):
        cnn_cfg = dict(cfg.get("cnn") or {})
        cnn_cfg.setdefault("ss", [[2, 2], [2, 2], [2, 1], [2, 1], [1, 1]])
        cnn_cfg.setdefault("ks", [[2, 2], [2, 2], [2, 1], [2, 1], [1, 1]])
        cnn_cfg.setdefault("hidden", int(m_cfg.get("backbone_channels", 256)))
        cnn_cfg.setdefault("dropout", float(m_cfg.get("dropout", 0.1)))
        pretrained = m_cfg.get("pretrained_backbone")
        pretrained_path = PROJECT_ROOT / pretrained if pretrained else None
        model = VGGCRNN(
            charset=charset,
            hidden=int(m_cfg.get("hidden", 256)),
            num_lstm_layers=int(m_cfg.get("num_lstm_layers", 2)),
            cnn_cfg=cnn_cfg,
            pretrained_path=pretrained_path,
            dropout=float(m_cfg.get("dropout", 0.1)),
        )
        return model.to(device), True
    model = CRNN(
        charset=charset,
        hidden=int(m_cfg.get("hidden", 256)),
        num_lstm_layers=int(m_cfg.get("num_lstm_layers", 2)),
    )
    return model.to(device), False


@torch.no_grad()
def evaluate(model, loader, device: str) -> tuple[float, float]:
    model.eval()
    all_preds, all_targets = [], []
    for images, targets, lengths in loader:
        images = images.to(device, non_blocking=True)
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

    fig.suptitle("CRNN — clean preprocessing + augmentation", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main(resume: bool = False, config_path: Path = DEFAULT_CONFIG) -> None:
    cfg = load_yaml(config_path)
    m_cfg, t_cfg, o_cfg, d_cfg = cfg["model"], cfg["train"], cfg["output"], cfg["data"]
    charset = cfg["charset"]
    set_seed(int(t_cfg.get("seed", 42)))
    torch.backends.cudnn.benchmark = True

    device = t_cfg["device"] if torch.cuda.is_available() else "cpu"
    log_dir = ensure_dir(PROJECT_ROOT / o_cfg["log_dir"])
    log = setup_logger("crnn.train", log_file=log_dir / "train.log")
    log.info("Device: %s | Charset (%d kí tự): %s", device, len(charset), charset)

    img_size = (int(m_cfg["img_h"]), int(m_cfg["img_w"]))
    rgb = bool(m_cfg.get("rgb", True))
    train_loader = build_dataloader(
        PROJECT_ROOT / d_cfg["train_labels"], charset, img_size, t_cfg["batch"],
        t_cfg["workers"], shuffle=True, augment=True, rgb=rgb, layout="heuristic",
        strength=t_cfg.get("aug_strength", "normal"),
    )
    val_loader = build_dataloader(
        PROJECT_ROOT / d_cfg["val_labels"], charset, img_size, t_cfg["batch"],
        t_cfg["workers"], shuffle=False, augment=False, rgb=rgb, layout="heuristic",
    )
    log.info("Train: %d | Val: %d | img=%dx%d | rgb=%s", len(train_loader.dataset), len(val_loader.dataset), img_size[1], img_size[0], rgb)

    model, is_vgg = build_crnn(cfg, device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    log.info("CRNN: %.2fM tham số | backbone=%s", n_params, "vgg19_bn" if is_vgg else "custom")

    base_lr = float(t_cfg["lr"])
    backbone_lr = base_lr * float(t_cfg.get("backbone_lr_scale", 0.1)) if is_vgg else base_lr
    bb_params = [p for n, p in model.named_parameters() if n.startswith("cnn.")]
    other_params = [p for n, p in model.named_parameters() if not n.startswith("cnn.")]
    optimizer = torch.optim.Adam(
        [
            {"params": bb_params, "lr": backbone_lr},
            {"params": other_params, "lr": base_lr},
        ],
        weight_decay=float(t_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[backbone_lr, base_lr],
        epochs=int(t_cfg["epochs"]),
        steps_per_epoch=len(train_loader),
        pct_start=float(t_cfg.get("pct_start", 0.1)),
        div_factor=10.0,
        final_div_factor=100.0,
    )
    ctc_loss = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    stopper = EarlyStopping(patience=int(t_cfg["patience"]))
    ckpt_path = PROJECT_ROOT / o_cfg["checkpoint"]
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    last_path = Path(str(ckpt_path).replace("_best", "_last"))

    history = {"epoch": [], "train_loss": [], "val_acc": [], "val_cer": []}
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
        log.info("▶ Resume từ epoch %d | best CER=%.4f", start_epoch, 1.0 - stopper.best)

    split_hash = _hash_file(PROJECT_ROOT / d_cfg["train_labels"])
    freeze_epochs = int(t_cfg.get("freeze_backbone_epochs", 0))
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

        for images, targets, lengths in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)  # (T, B, C)
            log_probs = logits.log_softmax(dim=-1)
            input_lengths = torch.full(
                (images.shape[0],), logits.shape[0], dtype=torch.long, device=device
            )
            loss = ctc_loss(log_probs, targets[:, : lengths.max()], input_lengths, lengths)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(t_cfg.get("grad_clip", 5.0)))
            optimizer.step()
            scheduler.step()

            loss_sum += float(loss.detach())
            n_batches += 1

        val_acc, val_cer = evaluate(model, val_loader, device)
        improved = stopper(1.0 - val_cer, epoch)

        history["epoch"].append(epoch)
        history["train_loss"].append(loss_sum / max(n_batches, 1))
        history["val_acc"].append(val_acc)
        history["val_cer"].append(val_cer)

        log.info(
            "Epoch %2d/%d | loss=%.4f | val Acc=%.4f CER=%.4f | best CER=%.4f | "
            "không cải thiện: %d/%d | %.1fs%s",
            epoch, int(t_cfg["epochs"]), loss_sum / max(n_batches, 1), val_acc, val_cer,
            1.0 - stopper.best, stopper.counter, stopper.patience,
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

    log.info("=== XONG: best CER=%.4f (epoch %d) ===", 1.0 - stopper.best, stopper.best_epoch)
    log.info("Checkpoint: %s", ckpt_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="tiếp tục từ checkpoint last")
    args = parser.parse_args()
    main(resume=args.resume)
