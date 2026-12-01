"""客观核对：音准、响度、削波。听感这里测不了，只管数字上有没有明显的错。"""
from pathlib import Path

import numpy as np

from .config import HOP, SR, THOP
from .lyrics import Syllable
from .pitch import extract_f0, hz_to_midi


def pitch_report(vocal: np.ndarray, target_f0: np.ndarray,
                 phrases: list[list[Syllable]]) -> dict:
    """重新测一遍合成人声的音高，和目标曲线比。只看每个字元音的中段。"""
    f0 = extract_f0(vocal)
    n = min(len(f0), len(target_f0))
    mask = np.zeros(n, dtype=bool)
    n_syll = 0
    for p in phrases:
        for s in p:
            n_syll += 1
            a = int((s.start + 0.25 * s.dur) / THOP)
            b = int((s.start + 0.9 * s.dur) / THOP)
            mask[a:max(a + 1, b)] = True
    voiced = mask & (f0[:n] > 0)
    if voiced.sum() == 0:
        return {"syllables": n_syll, "voiced_ratio": 0.0}
    cents = 100 * (hz_to_midi(f0[:n][voiced]) - hz_to_midi(target_f0[:n][voiced]))
    return {
        "syllables": n_syll,
        "voiced_ratio": float(voiced.sum() / max(mask.sum(), 1)),
        "median_abs_cents": float(np.median(np.abs(cents))),
        "within_50_cents": float(np.mean(np.abs(cents) < 50)),
        "octave_errors": float(np.mean(np.abs(cents) > 900)),
    }


def loudness_report(mix: np.ndarray) -> dict:
    import pyloudnorm as pyln
    meter = pyln.Meter(SR)
    lufs = float(meter.integrated_loudness(mix.T))
    peak = float(np.abs(mix).max())
    return {"lufs": lufs, "peak": peak, "clipped_samples": int((np.abs(mix) >= 0.999).sum())}


def plot_compare(path: Path, orig_vocal: np.ndarray | None, hachimi: np.ndarray,
                 target_f0: np.ndarray, phrases: list[list[Syllable]],
                 t0: float = 0.0, t1: float | None = None) -> None:
    """画原唱与合成人声的频谱对照图，叠上目标音高和每个字的位置。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    from .vocoder import wav_to_mel

    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False

    t1 = t1 if t1 is not None else len(hachimi) / SR
    a, b = int(t0 * SR), int(t1 * SR)
    rows = [("合成人声", hachimi[a:b])]
    if orig_vocal is not None:
        rows.insert(0, ("原唱人声", orig_vocal[a:b]))
    fig, axes = plt.subplots(len(rows), 1, figsize=(16, 4.2 * len(rows)), squeeze=False)
    for ax, (title, wav) in zip(axes[:, 0], rows):
        mel = wav_to_mel(wav)
        ax.imshow(mel.T, origin="lower", aspect="auto", cmap="magma",
                  extent=[t0, t0 + mel.shape[0] * THOP, 0, mel.shape[1]], vmin=-9, vmax=1)
        ax.set_title(title)
        ax.set_ylabel("梅尔频带")
    ax = axes[-1, 0]
    for p in phrases:
        for s in p:
            if t0 <= s.start < t1:
                ax.axvline(s.start, color="white", lw=0.5, alpha=0.6)
                ax.text(s.start + 0.01, 118, s.char, color="white", fontsize=11, va="top")
    ax.set_xlabel("时间（秒）")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)
