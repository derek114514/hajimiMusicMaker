"""音效：把 sfx/ 文件夹里的短音效（wow、曼波、哦耶……）插到乐句之间的空档里。

往 sfx/ 里放任意音频或视频文件即可（wav / mp3 / mp4 都行），文件名随意。
文件里如果同一个音效重复了很多遍（比如「一分钟纯享版」），只取第一声。
"""
from pathlib import Path

import numpy as np

from .audio import frame_rms, load_audio
from .config import ROOT, SR
from .lyrics import Syllable

SFX_DIR = ROOT / "sfx"
OVERLAP = 0.45   # 音效最多可以压到下一句开头这么多秒（wow 的尾巴盖住一点下一句没关系）
AUDIO_EXT = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".mp4", ".mkv", ".mov", ".webm"}


def first_event(wav: np.ndarray, max_len: float = 2.5) -> np.ndarray:
    """取出第一段连续的声音：去掉开头静音，在第一个明显停顿处截断。"""
    hop = 256
    env = frame_rms(wav, hop, 1024)
    if env.max() <= 1e-5:
        return wav[:0]
    thresh = env.max() * 10 ** (-32 / 20)
    active = env > thresh
    start = int(np.argmax(active))
    min_sound = int(0.15 * SR / hop)
    gap = int(0.18 * SR / hop)
    end = len(env)
    quiet = 0
    for i in range(start, len(env)):
        quiet = 0 if active[i] else quiet + 1
        if quiet >= gap and i - start > min_sound + gap:
            end = i - gap + 2
            break
    end = min(end, start + int(max_len * SR / hop))
    a, b = max(0, start * hop - 256), min(len(wav), end * hop + 512)
    out = wav[a:b].copy()
    k = min(len(out) // 4, int(0.01 * SR))
    if k > 0:
        ramp = np.linspace(0, 1, k, dtype=np.float32)
        out[:k] *= ramp
        out[-k:] *= ramp[::-1]
    return out


def load_sfx() -> list[tuple[str, np.ndarray]]:
    if not SFX_DIR.is_dir():
        return []
    out = []
    for path in sorted(SFX_DIR.iterdir()):
        if path.suffix.lower() not in AUDIO_EXT:
            continue
        clip = first_event(load_audio(path, mono=True))
        if len(clip) > 0.08 * SR:
            out.append((path.stem, clip))
    return out


def _active_rms(x: np.ndarray) -> float:
    env = frame_rms(x, 1024, 2048)
    if env.max() <= 0:
        return 0.0
    return float(np.sqrt(np.mean(env[env > env.max() * 0.05] ** 2)))


def place(phrases: list[list[Syllable]], n_samples: int, vocal: np.ndarray,
          min_gap: float = 0.45, min_spacing: float = 5.0, level_db: float = -1.5
          ) -> tuple[np.ndarray, list[tuple[float, str]]]:
    """返回 (音效轨 [n_samples], [(时刻, 名称), ...])。音效放在句尾之后的空档里。"""
    track = np.zeros(n_samples, dtype=np.float32)
    clips = load_sfx()
    placed: list[tuple[float, str]] = []
    if not clips:
        return track, placed
    ref = _active_rms(vocal)
    total = n_samples / SR
    last_t = -1e9
    which = 0
    for i, p in enumerate(phrases):
        if not p:
            continue
        end = p[-1].end
        nxt = phrases[i + 1][0].start if i + 1 < len(phrases) else total
        gap = nxt - end
        if gap < min_gap or end - last_t < min_spacing:
            continue
        name, clip = clips[which % len(clips)]
        dur = len(clip) / SR
        if dur > gap + OVERLAP:      # 空档装不下就跳过，允许压到下一句开头一点点
            fits = [(nm, c) for nm, c in clips if len(c) / SR <= gap + OVERLAP]
            if not fits:
                continue
            name, clip = fits[which % len(fits)]
            dur = len(clip) / SR
        start = end + min(0.08, max(0.0, (gap - dur) / 2))
        a = int(start * SR)
        b = min(n_samples, a + len(clip))
        cr = _active_rms(clip)
        g = (ref / cr) * 10 ** (level_db / 20) if cr > 1e-6 and ref > 0 else 1.0
        track[a:b] += clip[: b - a] * g
        placed.append((round(start, 2), name))
        last_t = start
        which += 1
    return track, placed
