"""音频读写。读取统一走 ffmpeg，所以 mp3 / m4a / flac / 视频都能直接读。"""
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import SR


def load_audio(path, sr: int = SR, mono: bool = False,
               start: float | None = None, duration: float | None = None) -> np.ndarray:
    """返回 float32 数组。mono=True 时形状 [n]，否则 [2, n]。"""
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if start is not None and start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(path)]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    # 声道转换自己做，不交给 ffmpeg：它在单声道和立体声之间互转时会偷偷改 3 dB 音量，
    # 前后量出来的响度就对不上了。单声道文件按单声道读，其余一律按立体声读。
    native = _channels(path)
    ch = 1 if native == 1 else 2
    cmd += ["-vn", "-f", "f32le", "-acodec", "pcm_f32le", "-ac", str(ch), "-ar", str(sr), "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"读取音频失败：{path}\n{proc.stderr.decode('utf-8', 'ignore')}")
    data = np.frombuffer(proc.stdout, dtype=np.float32)
    if ch == 1:
        return data.copy() if mono else np.stack([data, data])
    stereo = data.reshape(-1, 2).T
    if mono:
        return stereo.mean(0).astype(np.float32)
    return stereo.copy()


def _channels(path) -> int:
    cmd = ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels",
           "-of", "csv=p=0", str(path)]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout.strip().splitlines()
    out = out[0] if out else ""
    try:
        return int(out.strip().strip(","))
    except ValueError:
        return 2


def save_wav(path, audio: np.ndarray, sr: int = SR) -> None:
    """audio 为 [n] 或 [channels, n]。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = audio.T if audio.ndim == 2 else audio
    sf.write(str(path), data, sr, subtype="PCM_16")


def to_mp3(wav_path, mp3_path, bitrate: str = "256k") -> None:
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(wav_path),
           "-b:a", bitrate, str(mp3_path)]
    subprocess.run(cmd, check=True)


def probe_duration(path) -> float:
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration",
           "-of", "csv=p=0", str(path)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    return float(out)


def rms_db(x: np.ndarray) -> float:
    return 20 * np.log10(np.sqrt(np.mean(np.square(x)) + 1e-12))


def frame_rms(x: np.ndarray, hop: int, win: int) -> np.ndarray:
    """逐帧 RMS，帧数为 len(x)//hop + 1，帧中心对齐 hop 的整数倍。"""
    pad = win // 2
    xp = np.pad(x, (pad, pad))
    sq = np.cumsum(np.concatenate([[0.0], xp.astype(np.float64) ** 2]))
    n_frames = len(x) // hop + 1
    idx = np.arange(n_frames) * hop
    return np.sqrt((sq[idx + win] - sq[idx]) / win).astype(np.float32)
