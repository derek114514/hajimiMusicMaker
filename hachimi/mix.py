"""混音：让合成人声在音色、空间感、音量上都贴合原曲，再叠回伴奏。

有原唱可参照时（普通歌曲），「融入」靠四件事：
1. 音色匹配：量出原唱和合成人声各频段的能量，把合成人声的频响往原唱拉
   （合成人声天生偏亮偏薄，2–5 kHz 比真人唱歌多很多，不处理就刺耳）；
2. 空间匹配：量出原唱句尾拖了多长的尾音，给合成人声配差不多的混响；
3. 音量匹配：不只是整体一样响，而是每一句都跟着原唱那一句的响度走
   （主歌轻、副歌响），这样人声在伴奏里的位置自始至终和原曲一致；
4. 总线压缩：人声和伴奏叠在一起后轻轻压一下，让两者「粘」成一体。

没有原唱可参照时（纯音乐），用固定的柔化曲线和相对伴奏的固定音量。
"""
import numpy as np
from pedalboard import (Compressor, Gain, HighpassFilter, HighShelfFilter, Limiter, Pedalboard,
                        PeakFilter, Reverb)
from scipy.signal import fftconvolve, firwin2

from .audio import frame_rms
from .config import HOP, SR


def _active_rms(x: np.ndarray) -> float:
    """只统计有声部分的 RMS，避免长静音把数值拉低。"""
    env = frame_rms(x, 1024, 2048)
    if env.max() <= 0:
        return 0.0
    active = env[env > env.max() * 0.05]
    return float(np.sqrt(np.mean(active ** 2)))


def _ltas(x: np.ndarray, nfft: int = 4096) -> np.ndarray:
    """长时平均功率谱，只统计有声的帧。"""
    env = frame_rms(x, nfft // 2, nfft)
    thr = env.max() * 0.1
    acc = np.zeros(nfft // 2 + 1)
    k = 0
    win = np.hanning(nfft)
    for i in range(0, len(x) - nfft, nfft // 2):
        if env[i // (nfft // 2)] > thr:
            acc += np.abs(np.fft.rfft(x[i:i + nfft] * win)) ** 2
            k += 1
    return acc / max(k, 1)


def match_eq(x: np.ndarray, ref: np.ndarray, strength: float = 0.75,
             max_cut: float = 12.0, max_boost: float = 7.0) -> tuple[np.ndarray, dict]:
    """把 x 的频响往 ref 拉。按 1/3 倍频程比较，再做成线性相位滤波器。"""
    nfft = 4096
    fr = np.fft.rfftfreq(nfft, 1 / SR)
    sx, sr_ = _ltas(x, nfft), _ltas(ref, nfft)
    if sx.sum() <= 0 or sr_.sum() <= 0:
        return x, {}
    centers = 80.0 * 2 ** (np.arange(0, 24) / 3.0)          # 80 Hz – 16 kHz
    centers = centers[centers < 16000]
    diff = np.zeros(len(centers))
    for i, c in enumerate(centers):
        m = (fr >= c / 2 ** (1 / 6)) & (fr < c * 2 ** (1 / 6))
        a, b = sx[m].sum() + 1e-20, sr_[m].sum() + 1e-20
        diff[i] = 10 * np.log10(b / a)
    # 只比较「形状」：以 300–3000 Hz 的平均差为零点，整体音量另外处理
    mid = (centers >= 300) & (centers <= 3000)
    diff -= diff[mid].mean()
    diff = np.convolve(np.pad(diff, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    gain_db = np.clip(diff * strength, -max_cut, max_boost)
    # 80 Hz 以下和 16 kHz 以上不动
    f_pts = np.concatenate([[0, 60], centers, [18000, SR / 2]])
    g_pts = np.concatenate([[0, 0], gain_db, [gain_db[-1], gain_db[-1]]])
    taps = firwin2(2049, f_pts, 10 ** (g_pts / 20), fs=SR)
    y = fftconvolve(x, taps, mode="full")[1024:1024 + len(x)]
    info = {f"{int(c)}Hz": round(float(g), 1) for c, g in zip(centers[::3], gain_db[::3])}
    return y.astype(np.float32), info


def tail_decay_db(x: np.ndarray, f0: np.ndarray) -> float:
    """句尾停唱 120 毫秒后响度掉了多少 dB。掉得少说明带着长混响。测不出返回 nan。"""
    n = min(len(f0), len(x) // HOP + 1)
    voiced = f0[:n] > 0
    env = 20 * np.log10(np.maximum(frame_rms(x, HOP, 2048)[:n], 1e-7))
    drops = []
    for i in range(10, n - 20):
        if voiced[i - 8:i].all() and not voiced[i:i + 13].any():
            drops.append(env[i - 4:i].mean() - env[i + 10:i + 13].mean())
    return float(np.median(drops)) if len(drops) >= 3 else float("nan")


def _reverb(stereo: np.ndarray, wet: float, room: float) -> np.ndarray:
    return Pedalboard([Reverb(room_size=room, damping=0.55, wet_level=wet,
                              dry_level=1.0 - 0.35 * wet, width=1.0)])(stereo.astype(np.float32), SR)


def reverb_for(v: np.ndarray, decay_db: float) -> tuple[float, float, float]:
    """给合成人声 v 挑混响量，使它句尾的衰减和原唱差不多（略干一点，保住清晰度）。

    不靠公式猜，而是逐档试，量出来最接近的那一档。返回 (湿声比例, 房间大小, 实测衰减)。
    """
    if np.isnan(decay_db):
        return 0.14, 0.45, float("nan")
    from .pitch import extract_f0
    f0 = extract_f0(v)
    room = float(np.clip(0.3 + (32 - decay_db) / 80, 0.3, 0.6))
    # 量出来的「尾音」很长时，往往是和声或伴奏串进了人声轨，不全是混响；
    # 所以设个下限，不让混响加到发糊的程度。
    goal = max(decay_db + 2.0, 10.0)
    best = (0.0, room, float("nan"))
    best_err = float("inf")
    for wet in (0.0, 0.04, 0.07, 0.1, 0.13, 0.16, 0.2, 0.24, 0.28):
        y = _reverb(np.stack([v, v]), wet, room).mean(0) if wet > 0 else v
        got = tail_decay_db(y, f0)
        if np.isnan(got):
            continue
        if abs(got - goal) < best_err:
            best_err, best = abs(got - goal), (wet, room, got)
    return best


def ride_level(v: np.ndarray, ref: np.ndarray, spans: list[tuple[float, float]],
               amount: float = 0.8, limit_db: float = 6.0) -> tuple[np.ndarray, list[float]]:
    """逐句跟随：让合成人声每一句的响度都贴着原唱那一句（已经整体对齐过响度之后再做）。"""
    n = len(v)
    gain_db = np.zeros(n, dtype=np.float32)
    marks = np.zeros(n, dtype=bool)
    used = []
    for a, b in spans:
        i, j = max(0, int((a - 0.05) * SR)), min(n, int((b + 0.15) * SR))
        if j - i < int(0.15 * SR):
            continue
        rv = float(np.sqrt(np.mean(v[i:j] ** 2)))
        rr = float(np.sqrt(np.mean(ref[i:j] ** 2)))
        if rv < 1e-5 or rr < 1e-5:
            continue
        g = float(np.clip(20 * np.log10(rr / rv) * amount, -limit_db, limit_db))
        gain_db[i:j] = g
        marks[i:j] = True
        used.append(g)
    if not used:
        return v, []
    # 句与句之间的空档沿用最近一句的增益，再整体平滑，避免音量突变
    idx = np.arange(n)
    gain_db = np.interp(idx, idx[marks], gain_db[marks]).astype(np.float32)
    k = int(0.12 * SR)
    kernel = np.hanning(2 * k + 1)
    kernel /= kernel.sum()
    gain_db = fftconvolve(np.pad(gain_db, k, mode="edge"), kernel, mode="valid")[:n]
    return (v * 10 ** (gain_db / 20)).astype(np.float32), used


def mix(hachimi_vocal: np.ndarray, backing: np.ndarray, ref_mix: np.ndarray | None,
        lead_ref: np.ndarray | None = None, lead_f0: np.ndarray | None = None,
        spans: list[tuple[float, float]] | None = None,
        vocal_gain_db: float = 0.0, reverb: float = 1.0, eq_strength: float = 0.75,
        level_vs_backing_db: float = -4.0, glue: bool = True, fade: float = 0.25
        ) -> tuple[np.ndarray, dict]:
    """
    hachimi_vocal [n] 单声道；backing [2, n] 伴奏；ref_mix [2, n] 原曲这一段（用来对齐成品响度）；
    lead_ref [n] 原唱单声道（没有就按纯音乐处理）；spans 是每一句的起止时间。
    reverb 是倍数：1 = 和原唱差不多，0 = 完全不加，2 = 加倍。
    返回 (立体声 [2, n], 处理记录)。
    """
    info: dict = {}
    n = backing.shape[1]
    v = hachimi_vocal[:n]
    if len(v) < n:
        v = np.pad(v, (0, n - len(v)))

    v = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=90),
        Compressor(threshold_db=-22, ratio=3.0, attack_ms=8, release_ms=140),
    ])(v[None, :].astype(np.float32), SR)[0]

    has_ref = lead_ref is not None and _active_rms(lead_ref) > 1e-4
    if has_ref:
        if eq_strength > 0:
            v, info["eq_db"] = match_eq(v, lead_ref, strength=eq_strength)
        cur = _active_rms(v)
        if cur > 1e-6:
            v = v * (_active_rms(lead_ref) / cur)
        if spans:
            v, used = ride_level(v, lead_ref, spans)
            if used:
                info["ride_db_range"] = [round(min(used), 1), round(max(used), 1)]
    else:
        # 没有原唱可比：用固定曲线把刺耳的频段压一压，音量按伴奏定
        v = Pedalboard([
            PeakFilter(cutoff_frequency_hz=3200, gain_db=-4.0, q=0.9),
            HighShelfFilter(cutoff_frequency_hz=6500, gain_db=-3.0),
            PeakFilter(cutoff_frequency_hz=350, gain_db=1.5, q=0.8),
        ])(v[None, :].astype(np.float32), SR)[0]
        info["eq_db"] = "固定柔化曲线"
        target = _active_rms(backing.mean(0)) * 10 ** (level_vs_backing_db / 20)
        cur = _active_rms(v)
        if cur > 1e-6 and target > 1e-6:
            v = v * (target / cur)
    v = v * 10 ** (vocal_gain_db / 20)

    info["_processed_vocal"] = v.copy()   # 留给诊断用，流程里会取走另存
    stereo = np.stack([v, v])
    decay = tail_decay_db(lead_ref, lead_f0) if (has_ref and lead_f0 is not None) else float("nan")
    wet, room, got = reverb_for(v, decay)
    wet = float(np.clip(wet * reverb, 0.0, 0.5))
    info["orig_tail_decay_db"] = None if np.isnan(decay) else round(decay, 1)
    info["our_tail_decay_db"] = None if np.isnan(got) else round(got, 1)
    info["reverb_wet"] = round(wet, 3)
    info["reverb_room"] = round(room, 2)
    if wet > 0:
        stereo = _reverb(stereo, wet, room)

    out = backing + stereo
    if glue and float(np.abs(backing).max()) > 1e-4:
        # 总线上轻轻压一下：比值很小、启动慢，只为让人声和伴奏一起呼吸
        out = Pedalboard([Compressor(threshold_db=-16, ratio=1.5, attack_ms=30, release_ms=250)])(
            out.astype(np.float32), SR)

    # 成品整体响度对齐原曲这一段，不比原曲更响也不更轻
    if ref_mix is not None:
        try:
            import pyloudnorm as pyln
            meter = pyln.Meter(SR)
            ref = meter.integrated_loudness(ref_mix.T.astype(np.float64))
            cur_l = meter.integrated_loudness(out.T.astype(np.float64))
            if np.isfinite(ref) and np.isfinite(cur_l):
                gain = 10 ** (float(np.clip(ref - cur_l, -6.0, 6.0)) / 20)
                # 限幅器最多只允许压 1.5 dB，再多就会失真、发闷，宁可成品轻一点
                peak_now = float(np.abs(out).max())
                if peak_now > 0:
                    gain = min(gain, 10 ** (0.5 / 20) / peak_now)
                out = out * gain
        except ValueError:
            pass   # 片段太短测不了响度，跳过
    out = Pedalboard([Limiter(threshold_db=-1.0, release_ms=150), Gain(0)])(out.astype(np.float32), SR)
    peak = np.abs(out).max()
    if peak > 0.98:
        out = out * (0.98 / peak)

    k = int(fade * SR)
    if k > 0 and n > 2 * k:
        ramp = np.linspace(0, 1, k, dtype=np.float32)
        out[:, :k] *= ramp
        out[:, -k:] *= ramp[::-1]
    return out.astype(np.float32), info
