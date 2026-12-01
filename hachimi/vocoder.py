"""PC-NSF-HiFiGAN 声码器：输入梅尔频谱 + 音高曲线，输出波形。

网络结构改写自 openhachimi/hachimisampler 的 nsf_hifigan.py（Apache-2.0），
其上游为 openvpi/SingingVocoders。只保留了 2025.02 权重用到的 mini_nsf 分支。
"""
import json
from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from librosa.filters import mel as librosa_mel_fn
from torch.nn import Conv1d, ConvTranspose1d
from torch.nn.utils import remove_weight_norm, weight_norm

from .config import FMAX, FMIN, HOP, MEL_FLOOR, N_FFT, N_MELS, SR, VOCODER_CKPT, WIN

LRELU_SLOPE = 0.1


def _padding(kernel_size, dilation=1):
    return int((kernel_size * dilation - dilation) / 2)


class ResBlock1(nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=(1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList([
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=d,
                               padding=_padding(kernel_size, d)))
            for d in dilation
        ])
        self.convs2 = nn.ModuleList([
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=1,
                               padding=_padding(kernel_size, 1)))
            for _ in dilation
        ])

    def forward(self, x):
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = c1(F.leaky_relu(x, LRELU_SLOPE))
            xt = c2(F.leaky_relu(xt, LRELU_SLOPE))
            x = xt + x
        return x

    def remove_weight_norm(self):
        for layer in list(self.convs1) + list(self.convs2):
            remove_weight_norm(layer)


class Generator(nn.Module):
    def __init__(self, h: dict):
        super().__init__()
        if not h.get("mini_nsf"):
            raise ValueError("只支持 mini_nsf 结构的 PC-NSF-HiFiGAN 权重")
        rates = h["upsample_rates"]
        self.num_kernels = len(h["resblock_kernel_sizes"])
        self.num_upsamples = len(rates)
        self.source_sr = h["sampling_rate"] / int(np.prod(rates[2:]))
        self.upp = int(np.prod(rates[:2]))

        ch = h["upsample_initial_channel"]
        self.conv_pre = weight_norm(Conv1d(h["num_mels"], ch, 7, 1, padding=3))
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        for i, (u, k) in enumerate(zip(rates, h["upsample_kernel_sizes"])):
            ch //= 2
            self.ups.append(weight_norm(ConvTranspose1d(2 * ch, ch, k, u, padding=(k - u) // 2)))
            for k2, d in zip(h["resblock_kernel_sizes"], h["resblock_dilation_sizes"]):
                self.resblocks.append(ResBlock1(ch, k2, d))
            if i == 1:
                self.source_conv = Conv1d(1, ch, 1)
        self.conv_post = weight_norm(Conv1d(ch, 1, 7, 1, padding=3))

    def fastsinegen(self, f0):
        n = torch.arange(1, self.upp + 1, device=f0.device)
        s0 = f0.unsqueeze(-1) / self.source_sr
        ds0 = F.pad(s0[:, 1:, :] - s0[:, :-1, :], (0, 0, 0, 1))
        rad = s0 * n + 0.5 * ds0 * n * (n - 1) / self.upp
        rad2 = torch.fmod(rad[..., -1:].float() + 0.5, 1.0) - 0.5
        rad_acc = rad2.cumsum(dim=1).fmod(1.0).to(f0)
        rad += F.pad(rad_acc[:, :-1, :], (0, 0, 1, 0))
        rad = rad.reshape(f0.shape[0], 1, -1)
        return torch.sin(2 * np.pi * rad)

    def forward(self, x, f0):
        har_source = self.fastsinegen(f0)
        x = self.conv_pre(x)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = self.ups[i](x)
            if i == 1:
                x = x + self.source_conv(har_source)
            xs = None
            for j in range(self.num_kernels):
                y = self.resblocks[i * self.num_kernels + j](x)
                xs = y if xs is None else xs + y
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        return torch.tanh(x)

    def remove_weight_norm(self):
        for layer in self.ups:
            remove_weight_norm(layer)
        for block in self.resblocks:
            block.remove_weight_norm()
        remove_weight_norm(self.conv_pre)
        remove_weight_norm(self.conv_post)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)
def load_vocoder() -> Generator:
    with open(VOCODER_CKPT.with_name("config.json"), encoding="utf-8") as f:
        h = json.load(f)
    assert (h["sampling_rate"], h["hop_size"], h["num_mels"]) == (SR, HOP, N_MELS)
    model = Generator(h)
    state = torch.load(VOCODER_CKPT, map_location="cpu", weights_only=True)
    model.load_state_dict(state["generator"])
    model.eval()
    model.remove_weight_norm()
    return model.to(get_device())


@lru_cache(maxsize=4)
def _mel_basis(device_str: str) -> torch.Tensor:
    basis = librosa_mel_fn(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    return torch.from_numpy(basis).float().to(device_str)


def wav_to_mel(wav: np.ndarray, hop: int = HOP) -> np.ndarray:
    """单声道波形 → 对数梅尔频谱 [帧数, 128]。hop 可取更小的值以提高时间分辨率。"""
    device = get_device()
    y = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).to(device).unsqueeze(0)
    left = (WIN - hop) // 2
    right = (WIN - hop + 1) // 2
    if y.shape[-1] <= max(left, right):  # reflect 填充要求信号比填充长
        y = F.pad(y, (0, max(left, right) + 1 - y.shape[-1]))
    y = F.pad(y.unsqueeze(1), (left, right), mode="reflect").squeeze(1)
    spec = torch.stft(y, N_FFT, hop_length=hop, win_length=WIN,
                      window=torch.hann_window(WIN, device=device),
                      center=False, onesided=True, return_complex=True).abs()
    mel = torch.matmul(_mel_basis(str(device)), spec)
    mel = torch.log(torch.clamp(mel, min=1e-5))
    return mel.squeeze(0).T.cpu().numpy()


@torch.no_grad()
def render(mel: np.ndarray, f0: np.ndarray) -> np.ndarray:
    """mel [帧数, 128]（对数）、f0 [帧数]（Hz，全程 >0）→ 波形 [帧数 * HOP]。"""
    assert mel.shape[0] == f0.shape[0], (mel.shape, f0.shape)
    model = load_vocoder()
    device = next(model.parameters()).device
    m = torch.from_numpy(np.maximum(mel, MEL_FLOOR).astype(np.float32).T).unsqueeze(0).to(device)
    p = torch.from_numpy(f0.astype(np.float32)).unsqueeze(0).to(device)
    return model(m, p).view(-1).cpu().numpy()
