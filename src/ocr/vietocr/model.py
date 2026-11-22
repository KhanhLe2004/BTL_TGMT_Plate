"""VietOCR: wrapper model + fine-tune từ pretrained tiếng Việt.

Kiến trúc: VGG19-BN (CNN) + Language Transformer (Seq2Seq + attention).
Pretrained: https://vocr.vn/data/vietocr/vgg_transformer.pth (tự tải lần đầu).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.ocr.base import BaseOCR, OcrResult
from src.ocr.preprocess import to_single_line
from src.utils.common import PROJECT_ROOT, load_yaml, resize_pad
from src.utils.logger import get_logger

log = get_logger(__name__)

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "ocr" / "vietocr.yaml"
PRETRAINED_URL = "https://vocr.vn/data/vietocr/vgg_transformer.pth"
PRETRAINED_PATH = PROJECT_ROOT / "checkpoints" / "ocr" / "vietocr_pretrained.pth"


def build_model(config: dict, device: str = "cuda"):
    """Xây dựng VietOCR + Vocab theo config (lazy import tránh phụ thuộc nặng)."""
    from vietocr.model.transformerocr import VietOCR
    from vietocr.model.vocab import Vocab

    vocab = Vocab(config["vocab"])
    cnn_args = dict(config["cnn"])
    transformer_args = dict(config["transformer"])
    model = VietOCR(
        vocab_size=len(vocab),
        backbone=config["backbone"],
        cnn_args=cnn_args,
        transformer_args=transformer_args,
        seq_modeling=config["seq_modeling"],
    )
    return model.to(device), vocab


def download_pretrained(url: str = PRETRAINED_URL, dest: Path = PRETRAINED_PATH) -> Path:
    """Tải pretrained weights nếu chưa có."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("Tải pretrained vietocr từ %s ...", url)
    try:
        import gdown

        gdown.download(url, str(dest), quiet=False)
    except Exception:
        import urllib.request

        urllib.request.urlretrieve(url, dest)
    if not dest.exists() or dest.stat().st_size < 1_000_000:
        raise RuntimeError(
            f"Tải pretrained thất bại. Tải thủ công từ {url} → {dest}"
        )
    return dest


def load_weights_strict_false(model: torch.nn.Module, weights_path: Path, device: str) -> None:
    """Nạp pretrained bỏ qua lớp không khớp (FC theo vocab, v.v.)."""
    state_dict = torch.load(weights_path, map_location=torch.device("cpu"), weights_only=True)
    skipped, mismatched = [], []
    for name, param in model.named_parameters():
        if name not in state_dict:
            skipped.append(name)
        elif state_dict[name].shape != param.shape:
            mismatched.append((name, param.shape, state_dict[name].shape))
            del state_dict[name]
    model.load_state_dict(state_dict, strict=False)
    if mismatched:
        log.info("Lớp không khớp shape (sẽ train lại): %s", mismatched)


# ============================================================
# Wrapper theo interface chung
# ============================================================
class VietOCRModel(BaseOCR):
    """VietOCR fine-tune — tuân thủ BaseOCR."""

    name = "vietocr"

    def __init__(
        self,
        weights_path: str = "checkpoints/ocr/vietocr_best.pth",
        config_path: str | Path = DEFAULT_CONFIG,
        device: str = "cuda",
    ) -> None:
        super().__init__(weights_path, config_path, device)
        self.img_size = (32, 128)
        self.max_decode = 12  # label dài nhất 10 + margin

    def load(self) -> None:
        cfg = load_yaml(self.config_path)
        self.cfg = cfg
        self.img_size = (cfg["train"]["img_h"], cfg["train"]["img_w"])

        model, vocab = build_model(cfg, self.device)
        weights = Path(self.weights_path)
        if weights.exists():
            ckpt = torch.load(weights, map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt["model"])
            log.info("[vietocr] Đã nạp checkpoint fine-tune: %s", self.weights_path)
        else:
            # Fallback: pretrained zero-shot (CHỈ đúng khi chưa train)
            log.warning(
                "[vietocr] ⚠ KHÔNG tìm thấy checkpoint '%s' — dùng pretrained zero-shot "
                "(lớp phân loại 36 ký tự sẽ random, kết quả kém)!",
                self.weights_path,
            )
            pretrained = download_pretrained()
            load_weights_strict_false(model, pretrained, self.device)
        model.eval()
        self._model, self.vocab = model, vocab

    def recognize(self, image: np.ndarray, plate_shape: str | None = None) -> OcrResult:
        if not hasattr(self, "_model"):
            self.load()

        # Biển 2 dòng (vuông) → tách + ghép ngang thành 1 dòng
        image = to_single_line(image, plate_shape)

        # BGR → RGB, resize giữ tỉ lệ + pad trắng (32×128), chuẩn hoá /255
        rgb = image[..., ::-1]
        resized = resize_pad(rgb, self.img_size)
        tensor = (
            torch.from_numpy(resized.astype(np.float32) / 255.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device)
        )

        t0 = time.perf_counter()
        text, conf, char_confs = self._greedy_decode(tensor)
        time_ms = (time.perf_counter() - t0) * 1000.0
        return OcrResult(text=text, confidence=conf, char_confidences=char_confs, time_ms=time_ms)

    def _greedy_decode(self, img: torch.Tensor) -> tuple[str, float, list[float]]:
        """Decode greedy từng bước (giống vietocr.tool.translate) + conf từng kí tự."""
        model = self._model
        sos, eos = self.vocab.go, self.vocab.eos
        with torch.no_grad():
            src = model.cnn(img)
            memory = model.transformer.forward_encoder(src)

            sent = [sos]
            char_probs: list[float] = []
            for _ in range(self.max_decode):
                tgt = torch.LongTensor([[s] for s in sent]).to(img.device)  # (T, 1)
                out, memory = model.transformer.forward_decoder(tgt, memory)  # (1, T, V)
                prob = F.softmax(out[:, -1, :], dim=-1)  # (1, V)
                val, idx = prob.max(dim=-1)              # (1,) 1-D
                val, idx = float(val[0]), int(idx[0])
                if idx == eos:
                    break
                if idx > 3:  # bỏ pad/sos/eos/mask
                    char_probs.append(val)
                sent.append(idx)

        text = self.vocab.decode(sent)
        conf = sum(char_probs) / len(char_probs) if char_probs else 0.0
        return text, conf, char_probs

    def unload(self) -> None:
        if hasattr(self, "_model"):
            del self._model
        import gc

        gc.collect()
