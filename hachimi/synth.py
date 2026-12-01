"""人声合成：把填好词的音节拼成梅尔频谱，配上目标音高曲线，交给声码器出声。

做法和调音作者用的 UTAU 重采样器一致：辅音按原速放在音符起点之前，
元音拉伸到音符长度，音高由外部曲线决定。

为了不像合成器，参照东海帝皇原声量出来的数据补了几样东西：
- 音高：能取到原唱曲线就直接用；取不到的地方不走直线，而是加上起音滑入、
  长音颤音、缓慢漂移，再叠上采样自身的音高起伏（原声每个音内部约有 27 音分的起伏）；
- 时长：短促的字（哈、基、阿……）不硬拉成长音，超过能撑的长度就收住；
- 质感：拉伸出来的帧补回高频的逐帧波动和轻微的响度抖动。
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .config import HOP, MEL_FLOOR, N_MELS, SR, THOP
from .lyrics import Syllable
from .pitch import midi_to_hz, hz_to_midi
from .vocoder import render
from .voicebank import A_THOP, Sample, Voicebank

LEGATO_GAP = 0.06        # 两个音间隔小于它就连着唱
RELEASE = 0.05           # 句尾收音时长
MAX_F0_DEVIATION = 3.0   # 原唱曲线偏离音符超过这么多半音就不信它

# 以下数值按原声实测定标
MOD_UNTRUSTED = 0.7      # 没有原唱曲线时，叠回多少采样自身的音高起伏
MOD_TRUSTED = 0.25       # 有原唱曲线时只叠一点
VIBRATO_MIN_DUR = 0.45   # 超过这个长度的音才加颤音
HF_NOISE = 0.0           # 拉伸帧的高频逐帧波动。实测会让长音发沙（嘶哑），已关闭
SHIMMER_DB = 0.6         # 响度缓慢抖动的幅度


def build_f0(phrases: list[list[Syllable]], orig_f0: np.ndarray | None,
             n_frames: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """生成全程连续的目标音高（MIDI，未移调）和「取自原唱」的权重 [0,1]。"""
    rng = np.random.default_rng(1000 + seed)
    midi = np.full(n_frames, np.nan)
    trusted = np.zeros(n_frames, dtype=bool)
    orig_midi = hz_to_midi(orig_f0) if orig_f0 is not None else None
    for p in phrases:
        for s in p:
            for n in s.notes:
                a = max(0, int(round(n.start / THOP)))
                b = min(n_frames, int(round(n.end / THOP)))
                if b <= a:
                    continue
                seg = np.full(b - a, n.pitch)
                if orig_midi is not None:
                    o = orig_midi[a:b]
                    ok = (orig_f0[a:b] > 0) & (np.abs(o - n.pitch) < MAX_F0_DEVIATION)
                    if ok.sum() >= max(2, 0.5 * (b - a)):
                        idx = np.arange(b - a)
                        seg = np.interp(idx, idx[ok], o[ok])
                        trusted[a:b] = True
                midi[a:b] = seg
    valid = ~np.isnan(midi)
    if not valid.any():
        return np.full(n_frames, 69.0), np.zeros(n_frames)
    idx = np.arange(n_frames)
    midi = np.interp(idx, idx[valid], midi[valid])
    w = np.clip(gaussian_filter1d(trusted.astype(float), 2.0), 0, 1)
    # 平直的音符台阶磨成滑音（约 90 毫秒），原唱曲线只做极轻的平滑
    midi = w * gaussian_filter1d(midi, 0.8) + (1 - w) * gaussian_filter1d(midi, 2.8)

    # —— 以下只作用在没有原唱曲线的地方 ——
    extra = np.zeros(n_frames)
    for p in phrases:
        for i, s in enumerate(p):
            a = max(0, int(round(s.start / THOP)))
            b = min(n_frames, int(round(s.end / THOP)))
            if b - a < 3:
                continue
            t = (np.arange(a, b) - a) * THOP
            if i == 0:   # 句首从略低处滑入
                extra[a:b] += -rng.uniform(0.35, 0.6) * np.exp(-t / 0.045)
            if s.dur >= VIBRATO_MIN_DUR:   # 长音加颤音，延迟进入、逐渐加深
                delay = min(0.2, 0.4 * s.dur)
                depth = rng.uniform(0.18, 0.3)
                rate = rng.uniform(5.3, 6.1)
                ramp = np.clip((t - delay) / 0.25, 0, 1)
                extra[a:b] += depth * ramp * np.sin(2 * np.pi * rate * (t - delay) + rng.uniform(0, 2 * np.pi))
            last = i + 1 == len(p) or p[i + 1].start - s.end > LEGATO_GAP
            if last:     # 句尾轻微下滑
                tail = np.clip((t - (s.dur - 0.09)) / 0.09, 0, 1)
                extra[a:b] += -rng.uniform(0.3, 0.5) * tail ** 2
    drift = gaussian_filter1d(rng.standard_normal(n_frames), 14) * 14 ** 0.5 * 0.5
    jitter = gaussian_filter1d(rng.standard_normal(n_frames), 2) * 2 ** 0.5 * 0.5
    extra += 0.06 * drift + 0.025 * jitter
    midi = midi + (1 - 0.85 * w) * extra
    return midi, w


def _sample_frames(sample: Sample, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """按采样内时间 u（秒）取梅尔帧和采样自身的音高起伏，线性插值。"""
    pos = np.clip(u / A_THOP - 0.5, 0, sample.mel.shape[0] - 1)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, sample.mel.shape[0] - 1)
    w = pos - i0
    mel = sample.mel[i0] * (1 - w[:, None]) + sample.mel[i1] * w[:, None]
    dev = sample.f0_dev[i0] * (1 - w) + sample.f0_dev[i1] * w
    return mel, dev


def formant_shift(mel: np.ndarray, semitones: float) -> np.ndarray:
    """把频谱包络沿频率轴整体平移（共鸣 / 共振峰移动），不改音高。

    负值让声线听起来更成熟、更厚；正值更稚嫩、更尖。
    把高音声线降到低音区唱时，共鸣也跟着下移一点，才不会不男不女。
    """
    if abs(semitones) < 0.05:
        return mel
    import librosa
    from .config import FMAX, FMIN
    freqs = librosa.mel_frequencies(n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    src = freqs / (2 ** (semitones / 12))            # 输出的每个频带，取自输入的哪个频率
    pos = np.interp(src, freqs, np.arange(N_MELS))
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, N_MELS - 1)
    w = pos - i0
    out = mel[:, i0] * (1 - w) + mel[:, i1] * w
    # 下移后最高的几个频带没有来源，按原来的滚降趋势补上，避免顶部出现一道亮边
    if semitones < 0:
        top = int(np.searchsorted(freqs, freqs[-1] * 2 ** (semitones / 12)))
        if top < N_MELS:
            out[:, top:] = np.minimum(out[:, top:], out[:, top - 1:top] - 0.15 * np.arange(1, N_MELS - top + 1))
    return np.maximum(out, MEL_FLOOR).astype(np.float32)


_HF_PROFILE = np.clip((np.arange(N_MELS) - 45) / 35.0, 0.0, 1.0)   # 高频噪声随频带渐强


def render_phrase(phrase: list[Syllable], vb: Voicebank, midi: np.ndarray, trust: np.ndarray,
                  transpose: float, n_frames: int, earliest: float,
                  gains_db: dict[int, float] | None, rng: np.random.Generator,
                  formant: float = 0.0) -> tuple[np.ndarray, int]:
    """渲染一个乐句。返回 (波形, 起始采样位置)。earliest 为允许占用的最早时刻。"""
    samples = [vb[s.char] for s in phrase]
    k = len(phrase)

    # 每个音节的三个时刻：段起点 ts（辅音开始）、元音起点 tv、段终点 te
    tv = [s.start for s in phrase]
    ts = [0.0] * k
    te = [0.0] * k
    for i in range(k):
        con = samples[i].consonant
        if i == 0:
            con = min(con, max(0.0, tv[0] - earliest))
        else:
            prev_vowel = phrase[i - 1].end - tv[i - 1]
            legato = tv[i] - phrase[i - 1].end < LEGATO_GAP
            room = (tv[i] - tv[i - 1]) * 0.4 if legato else tv[i] - phrase[i - 1].end + 0.3 * prev_vowel
            con = min(con, max(0.0, room))
        ts[i] = tv[i] - con
    for i in range(k):
        if i + 1 < k and tv[i + 1] - phrase[i].end < LEGATO_GAP:
            te[i] = ts[i + 1]
        else:
            te[i] = min(phrase[i].end, ts[i + 1]) if i + 1 < k else phrase[i].end
        # 只在极端情况下才提前收住（超过能撑长度的 3 倍）。平时宁可多拉一点，
        # 也不在原唱拖长音的地方留空洞——留空洞听起来就是卡顿。
        te[i] = min(te[i], tv[i] + max(3.0 * samples[i].capacity, 1.2))
        te[i] = max(te[i], tv[i] + 0.03)

    fa = max(0, int(np.floor(ts[0] / THOP)) - 3)
    fb = min(n_frames, int(np.ceil((te[-1] + RELEASE) / THOP)) + 4)
    T = fb - fa
    mel = np.full((T, N_MELS), MEL_FLOOR, dtype=np.float32)
    mod = np.zeros(T)
    centers = (np.arange(fa, fb) + 0.5) * THOP
    shimmer = gaussian_filter1d(rng.standard_normal(T), 3) * 3 ** 0.5 * 0.6 * SHIMMER_DB

    for i in range(k):
        smp = samples[i]
        ends_open = not (i + 1 < k and te[i] >= ts[i + 1] - 1e-6)   # 后面有停顿
        seg_end = te[i] + (RELEASE if ends_open else 0.0)
        sel = np.where((centers >= ts[i]) & (centers < seg_end))[0]
        if len(sel) == 0:
            continue
        tau = centers[sel]
        u = np.empty(len(sel))
        con_out = tv[i] - ts[i]
        in_con = tau < tv[i]
        if con_out > 1e-6:
            u[in_con] = (tau[in_con] - ts[i]) / con_out * smp.consonant
        # 元音：开头一小段原速，后面线性拉伸或压缩到目标长度
        x = tau[~in_con] - tv[i]
        Lv = max(te[i] - tv[i], 1e-3)
        Sv = max(smp.vowel, 1e-3)
        head = min(0.05, 0.5 * min(Lv, Sv))
        rate = (Sv - head) / max(Lv - head, 1e-3)          # <1 表示在拉伸
        xv = np.where(x < head, x, head + (x - head) * rate)
        u[~in_con] = smp.consonant + np.minimum(xv, Sv)
        frames, dev = _sample_frames(smp, u)

        # 拉伸会把高频的自然波动抹平，这里按拉伸程度补回去
        stretch = float(np.clip(1.0 / max(rate, 1e-3) - 1.0, 0.0, 1.0))
        if stretch > 0 and HF_NOISE > 0:
            vowel_rows = np.where(~in_con)[0]
            noise = rng.standard_normal((len(vowel_rows), N_MELS)) * (HF_NOISE * stretch) * _HF_PROFILE
            frames[vowel_rows] += noise
        frames[~in_con] += (shimmer[sel][~in_con] * np.log(10) / 20)[:, None]

        if gains_db and id(phrase[i]) in gains_db:
            frames = frames + gains_db[id(phrase[i])] * np.log(10) / 20
        if ends_open:   # 收音：最后一段线性淡出到静音
            fade = np.clip((seg_end - tau) / RELEASE, 0, 1)[:, None]
            frames = MEL_FLOOR + (frames - MEL_FLOOR) * np.where(tau[:, None] > te[i], fade, 1.0)
        mel[sel] = np.maximum(frames, MEL_FLOOR)
        mod[sel] = np.where(in_con, 0.0, dev)

    # 音节接缝处在时间方向轻微平滑，避免频谱突变产生的「咔」声
    for i in range(1, k):
        b = int(round(ts[i] / THOP)) - fa
        if 2 <= b < T - 2 and te[i - 1] >= ts[i] - 1e-6:
            left, right = mel[b - 2].copy(), mel[b + 1].copy()
            for j, wgt in zip(range(b - 1, b + 1), (1 / 3, 2 / 3)):
                mel[j] = 0.5 * mel[j] + 0.5 * ((1 - wgt) * left + wgt * right)

    mel = formant_shift(mel, formant)
    w = trust[fa:fb]
    amount = MOD_TRUSTED * w + MOD_UNTRUSTED * (1 - w)
    curve = midi[fa:fb] + transpose + gaussian_filter1d(mod, 1.0) * amount
    wav = render(mel, midi_to_hz(curve).astype(np.float32))
    return wav, fa * HOP


def dynamics_gains(phrases: list[list[Syllable]], vocal_rms: np.ndarray, hop: int,
                   amount: float = 0.5, limit_db: float = 4.0, boost_db: float = 2.0
                   ) -> dict[int, float]:
    """按原唱每个字的响度给合成人声加一点强弱变化。amount=0 关闭。"""
    levels: dict[int, float] = {}
    for p in phrases:
        for s in p:
            a = int(s.start * SR / hop)
            b = max(a + 1, int(s.end * SR / hop))
            seg = vocal_rms[a:b]
            if len(seg):
                levels[id(s)] = 20 * np.log10(float(np.sqrt(np.mean(seg ** 2))) + 1e-6)
    if not levels:
        return {}
    ref = float(np.median(list(levels.values())))
    # 往上推的幅度收紧：推得太响会让声码器在高潮处发毛
    return {k: float(np.clip((v - ref) * amount, -limit_db, boost_db)) for k, v in levels.items()}


def synthesize(phrases: list[list[Syllable]], vb: Voicebank, n_samples: int,
               orig_f0: np.ndarray | None = None, transpose: float = 0.0,
               vocal_rms: np.ndarray | None = None, rms_hop: int = HOP,
               dynamics: float = 0.5, seed: int = 0, formant: float = 0.0,
               fold: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """返回 (人声波形 [n_samples], 目标音高 Hz [帧数])。"""
    n_frames = n_samples // HOP + 1
    midi, trust = build_f0(phrases, orig_f0, n_frames, seed)
    gains = dynamics_gains(phrases, vocal_rms, rms_hop, dynamics) if (
        vocal_rms is not None and dynamics > 0) else None
    rng = np.random.default_rng(2000 + seed)
    out = np.zeros(n_samples + HOP * 8, dtype=np.float32)
    shift = np.full(n_frames, float(transpose))
    earliest = 0.0
    for p in phrases:
        if not p:
            continue
        t = transpose + (phrase_fold(p, vb, transpose) if fold else 0)
        a = max(0, int(p[0].start / THOP) - 12)
        b = min(n_frames, int(p[-1].end / THOP) + 12)
        shift[a:b] = t
        wav, pos = render_phrase(p, vb, midi, trust, t, n_frames, earliest, gains, rng, formant)
        end = min(len(out), pos + len(wav))
        out[pos:end] += wav[: end - pos]
        earliest = p[-1].end + RELEASE
    return out[:n_samples], midi_to_hz(midi + shift).astype(np.float32)


def auto_transpose(phrases: list[list[Syllable]], vb: Voicebank,
                   stay: float = 2.0, below_center: float = 4.0) -> int:
    """只按八度移调（伴奏不动，所以不能移别的），让旋律落在声库最自然的音区。"""
    pitches, weights = [], []
    for p in phrases:
        for s in p:
            for n in s.notes:
                pitches.append(n.pitch)
                weights.append(n.dur)
    if not pitches:
        return 0
    order = np.argsort(pitches)
    cum = np.cumsum(np.array(weights)[order])
    median = float(np.array(pitches)[order][np.searchsorted(cum, cum[-1] / 2)])
    # 优先留在原唱的八度：升八度会又尖又不像原曲，只有原唱低到声库实在唱不了才升。
    # 目标音区取声库自然音高往下 4 个半音（低一点更润），每挪一个八度罚 2 分。
    # 纯音乐没有「原唱的八度」可言，调用方会把 stay 调小，让声线落在自己舒服的音区。
    target = vb.center_midi - below_center
    return 12 * min((-3, -2, -1, 0, 1, 2), key=lambda k: abs(median + 12 * k - target) + stay * abs(k))


def phrase_fold(phrase: list[Syllable], vb: Voicebank, transpose: float) -> int:
    """个别乐句落到声库音域外时，单独把这一句挪一个八度（旋律走向不变）。"""
    pitches = [n.pitch for s in phrase for n in s.notes]
    weights = [n.dur for s in phrase for n in s.notes]
    if not pitches:
        return 0
    mean = float(np.average(pitches, weights=weights)) + transpose
    if mean < vb.center_midi - 16:
        return 12
    if mean > vb.center_midi + 9:
        return -12
    return 0
