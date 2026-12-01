"""音高曲线提取（FCPE）。输出与声码器帧率对齐：每 HOP 个采样一帧，无声帧为 0。"""
from functools import lru_cache

import numpy as np
import torch

from .config import HOP, SR
from .vocoder import get_device


@lru_cache(maxsize=1)
def _model():
    from torchfcpe import spawn_bundled_infer_model
    return spawn_bundled_infer_model(device=str(get_device()))


@torch.no_grad()
def extract_f0(wav: np.ndarray, sr: int = SR, hop: int = HOP,
               f0_min: float = 65.0, f0_max: float = 1400.0,
               threshold: float = 0.006) -> np.ndarray:
    """wav 为单声道。返回 [len(wav)//hop + 1] 的 f0（Hz），无声为 0。"""
    n_frames = len(wav) // hop + 1
    if len(wav) < sr * 0.03:
        return np.zeros(n_frames, dtype=np.float32)
    audio = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))[None, :, None]
    f0 = _model().infer(
        audio.to(get_device()),
        sr=sr,
        decoder_mode="local_argmax",
        threshold=threshold,
        f0_min=f0_min,
        f0_max=f0_max,
        interp_uv=False,
        output_interp_target_length=n_frames,
    )
    return f0.reshape(-1).cpu().numpy().astype(np.float32)


def hz_to_midi(f: np.ndarray | float) -> np.ndarray:
    f = np.asarray(f, dtype=np.float64)
    out = np.zeros_like(f)
    mask = f > 0
    out[mask] = 69 + 12 * np.log2(f[mask] / 440.0)
    return out


def midi_to_hz(m: np.ndarray | float) -> np.ndarray:
    return 440.0 * 2 ** ((np.asarray(m, dtype=np.float64) - 69) / 12)
