"""声库：一个文件夹，里面每个 wav 是一个单字采样。

文件名 = 汉字 + 可选编号，例如 `哈.wav`、`哈2.wav`、`米_长.wav`。
同一个字有多个采样时自动挑元音最长、最干净的那个。
想换音源，往 voicebank/ 下新建文件夹，按同样规则放 wav 即可。
"""
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import frame_rms, load_audio
from .config import SR, VOICEBANK
from .pitch import extract_f0, hz_to_midi
from .vocoder import wav_to_mel

ANALYSIS_HOP = 128  # 采样分析用更细的帧移，短采样也有足够的帧
A_THOP = ANALYSIS_HOP / SR

# 声母类型决定辅音大致多长。按字查表，查不到就纯靠检测。
PINYIN = {
    "哈": "ha", "基": "ji", "米": "mi", "曼": "man", "波": "bo", "南": "nan", "北": "bei",
    "绿": "lv", "豆": "dou", "阿": "a", "啊": "a", "西": "xi", "噶": "ga", "库": "ku",
    "那": "na", "路": "lu", "呀": "ya", "摸": "mo", "哦": "o", "喵": "miao", "耶": "ye",
    "咪": "mi", "嘎": "ga", "莫": "mo", "多": "duo", "诶": "ei", "哟": "yo",
}
# (最短, 最长) 秒；None 表示固定比例
ASPIRATED = set("hjqxkptcsf") | {"zh", "ch", "sh"}
STOP = set("bdgz")
SONORANT = set("mnlr")


def _initial(pinyin: str) -> str:
    if pinyin[:2] in ("zh", "ch", "sh"):
        return pinyin[:2]
    return pinyin[0] if pinyin[0] not in "aeiouv" else ""


@dataclass
class Sample:
    char: str
    path: Path
    mel: np.ndarray        # [帧, 128]，帧移 ANALYSIS_HOP，已做响度归一
    consonant: float       # 辅音时长（秒），即元音起点
    duration: float        # 总时长（秒）
    pitch_midi: float      # 采样自身的音高中位数，检测不到为 nan
    score: float           # 质量分，越大越好
    f0_dev: np.ndarray = None   # [帧]，采样自身音高相对中位数的起伏（半音），与 mel 帧对齐

    @property
    def capacity(self) -> float:
        """这个字的元音最多能撑多长（秒）而不明显失真。短促的字撑不了长音。"""
        return max(2.5 * self.vowel, 0.25)

    @property
    def vowel(self) -> float:
        return self.duration - self.consonant


def _trim(wav: np.ndarray, thresh_db: float = -40.0) -> np.ndarray:
    env = frame_rms(wav, 64, 512)
    peak = env.max()
    if peak <= 0:
        return wav
    active = np.where(env > peak * 10 ** (thresh_db / 20))[0]
    a = max(0, active[0] * 64 - 256)
    b = min(len(wav), active[-1] * 64 + 256)
    return wav[a:b]


def _voiced_onset(wav: np.ndarray) -> float:
    """元音起点：低频段（<1 kHz）能量第一次冲到自身峰值的 25% 的时刻。"""
    spec = np.abs(_stft(wav))
    freqs = np.fft.rfftfreq(1024, 1 / SR)
    low = spec[freqs < 1000].sum(axis=0)
    if low.max() <= 0:
        return 0.0
    low = np.convolve(low, np.ones(3) / 3, mode="same")
    idx = int(np.argmax(low > 0.25 * low.max()))
    return idx * ANALYSIS_HOP / SR


def _stft(wav: np.ndarray, n_fft: int = 1024, hop: int = ANALYSIS_HOP) -> np.ndarray:
    pad = n_fft // 2
    x = np.pad(wav, (pad, pad))
    n = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    return np.fft.rfft(x[idx] * np.hanning(n_fft), axis=1).T


def harmonic_clarity(wav: np.ndarray, f0_hz: float) -> float:
    """谐波峰相对谐波之间谷底高出多少 dB，在元音中段取几处平均。越大越干净。

    采样里混了伴奏或底噪时谷底会被填平，这个值就低；用这种采样唱长音会发沙。
    采样太短测不了时返回 nan。
    """
    n = 4096
    vals = []
    for c in np.linspace(0.3, 0.7, 5):
        mid = int(len(wav) * c)
        if mid - n // 2 < 0 or mid + n // 2 > len(wav):
            continue
        seg = wav[mid - n // 2: mid + n // 2] * np.hanning(n)
        spec = 20 * np.log10(np.abs(np.fft.rfft(seg)) + 1e-9)
        fr = np.fft.rfftfreq(n, 1 / SR)
        peaks, valleys = [], []
        k = 1
        while k * f0_hz < 6000:
            if k * f0_hz > 800:
                a = (fr > k * f0_hz * 0.94) & (fr < k * f0_hz * 1.06)
                b = (fr > (k + 0.4) * f0_hz) & (fr < (k + 0.6) * f0_hz)
                if a.any() and b.any():
                    peaks.append(spec[a].max())
                    valleys.append(spec[b].mean())
            k += 1
        if peaks:
            vals.append(np.mean(peaks) - np.mean(valleys))
    return float(np.mean(vals)) if vals else float("nan")


def analyze(path: Path, char: str) -> Sample:
    wav = _trim(load_audio(path, mono=True))
    peak = np.abs(wav).max()
    if peak > 0:
        wav = wav * (0.5 / peak)
    duration = len(wav) / SR

    detected = _voiced_onset(wav)
    ini = _initial(PINYIN[char]) if char in PINYIN else None
    if ini is None:
        consonant = float(np.clip(detected, 0.0, 0.15))
    elif ini == "":
        consonant = 0.0
    elif ini in SONORANT:      # 鼻音边音从头就有声，检测不到边界，按比例给
        consonant = min(0.06, 0.3 * duration)
    elif ini in STOP:
        consonant = float(np.clip(detected, 0.01, 0.05))
    else:                      # 送气音、擦音
        consonant = float(np.clip(detected, 0.03, 0.15))
    consonant = min(consonant, 0.6 * duration)

    # 音高与干净程度：把短采样垫长再测，避免模型吃不到足够上下文
    padded = np.concatenate([np.zeros(SR // 4, np.float32), wav, np.zeros(SR // 4, np.float32)])
    f0 = extract_f0(padded, hop=ANALYSIS_HOP)
    f0 = f0[SR // 4 // ANALYSIS_HOP: SR // 4 // ANALYSIS_HOP + len(wav) // ANALYSIS_HOP + 1]
    v0 = int(consonant / A_THOP)
    vf0 = f0[v0:]
    voiced = vf0 > 0
    voiced_ratio = float(voiced.mean()) if len(vf0) else 0.0
    pitch_midi = float(np.median(hz_to_midi(vf0[voiced]))) if voiced.sum() >= 3 else float("nan")

    # 采样自身的音高起伏：合成时按比例叠回去，保留原声的「活气」
    n_mel_frames = len(wav) // ANALYSIS_HOP
    dev = np.zeros(max(n_mel_frames, 1), dtype=np.float32)
    if not np.isnan(pitch_midi):
        m = hz_to_midi(f0[:len(dev)])
        ok = f0[:len(dev)] > 0
        ok[:v0] = False
        if ok.sum() >= 3:
            idx = np.arange(len(dev))
            filled = np.interp(idx, idx[ok], m[ok][: ok.sum()]) - pitch_midi
            filled[:v0] = filled[v0] if v0 < len(filled) else 0.0
            dev[: len(filled)] = np.clip(filled, -0.8, 0.8)

    # 响度归一：让每个采样元音段的 RMS 一致
    vowel_wav = wav[int(consonant * SR):]
    vr = np.sqrt(np.mean(vowel_wav ** 2)) if len(vowel_wav) else 0.0
    gain = 0.1 / vr if vr > 1e-5 else 1.0
    mel = wav_to_mel(wav * gain, hop=ANALYSIS_HOP)

    vowel_len = duration - consonant
    # 质量分：元音越长越好（封顶 0.6 秒），有声比例高、谐波干净的优先
    clarity = harmonic_clarity(wav, float(440 * 2 ** ((pitch_midi - 69) / 12)))         if not np.isnan(pitch_midi) else float("nan")
    clean = 0.8 if np.isnan(clarity) else float(np.clip((clarity - 12) / 18, 0.3, 1.0))
    score = min(vowel_len, 0.6) * (0.3 + 0.7 * voiced_ratio) * clean
    if len(dev) < mel.shape[0]:
        dev = np.pad(dev, (0, mel.shape[0] - len(dev)), mode="edge")
    return Sample(char, path, mel, consonant, duration, pitch_midi, score, dev[: mel.shape[0]])


class Voicebank:
    def __init__(self, name: str = "default"):
        folder = VOICEBANK / name
        if not folder.is_dir():
            raise FileNotFoundError(f"找不到声库文件夹：{folder}")
        self.name = name
        self.takes: dict[str, list[Sample]] = {}
        for path in sorted(folder.glob("*.wav")):
            m = re.match(r"^([^\d_\-\s]+)", path.stem)
            if not m:
                continue
            char = m.group(1)[0]
            self.takes.setdefault(char, []).append(analyze(path, char))
        if not self.takes:
            raise FileNotFoundError(f"声库里没有 wav：{folder}")
        self.best: dict[str, Sample] = {
            c: max(samples, key=lambda s: s.score) for c, samples in self.takes.items()
        }
        pitches = [s.pitch_midi for s in self.best.values() if not np.isnan(s.pitch_midi)]
        self.center_midi = float(np.median(pitches)) if pitches else 69.0

    def __contains__(self, char: str) -> bool:
        return char in self.best

    def __getitem__(self, char: str) -> Sample:
        return self.best[char]

    @property
    def chars(self) -> set[str]:
        return set(self.best)

    @property
    def capacities(self) -> dict[str, float]:
        return {c: s.capacity for c, s in self.best.items()}
