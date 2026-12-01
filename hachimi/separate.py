"""人声 / 伴奏分离（Demucs）。"""
from functools import lru_cache

import numpy as np
import torch

from .config import SR
from .vocoder import get_device


@lru_cache(maxsize=1)
def _model():
    from demucs.pretrained import get_model
    model = get_model("htdemucs")
    model.eval()
    return model


@torch.no_grad()
def separate(mix: np.ndarray) -> dict[str, np.ndarray]:
    """mix: [2, n]，44.1 kHz。返回各条分轨，形状都是 [2, n]：

    vocals   人声
    inst     伴奏 = 原曲减人声（比把其余三轨相加更完整）
    drums    鼓
    bass     贝斯
    melodic  旋律乐器 = 原曲去掉鼓和贝斯（纯音乐模式下从这一轨里找主旋律）
    """
    from demucs.apply import apply_model
    model = _model()
    assert model.samplerate == SR, model.samplerate
    device = get_device()
    wav = torch.from_numpy(mix).float()
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    wav = (wav - mean) / std
    out = apply_model(model, wav[None], device=device, split=True, overlap=0.25,
                      shifts=1, progress=False)[0]
    out = out * std + mean
    stem = {name: out[model.sources.index(name)].cpu().numpy().astype(np.float32)
            for name in ("vocals", "drums", "bass")}
    if device.type == "cuda":
        torch.cuda.empty_cache()
    stem["inst"] = (mix - stem["vocals"]).astype(np.float32)
    stem["melodic"] = (mix - stem["drums"] - stem["bass"]).astype(np.float32)
    return stem
