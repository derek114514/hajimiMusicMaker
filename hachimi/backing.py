"""哈基米伴奏：把原伴奏里的鼓点、贝斯线、和弦，分别用哈基米的声音重新演奏一遍。

- 鼓：  底鼓用短促的「波」，军鼓用「哈」，镲用「西」的齿音，落点跟原曲的鼓一致；
- 贝斯：「曼、波、曼、波」一个音一个字地跟着原曲贝斯线跳，每个音都很短；
- 和弦：三个声部按拍子齐唱「哈 · 基 · 米 ·（停）」，唱的是当前和弦的音。

所有声音都是短促的、落在声库自然的音区里。
第一版用的是拖长的「啊——」加压得很低的贝斯，听起来像男人呻吟，已废弃：
长音 + 开口元音 + 低音区，这三样凑在一起就不再像哈基米了。

每一部分的音量都对齐原曲里对应的那一轨，所以整体平衡和原伴奏接近。
得到的这条伴奏再由流程按比例和原伴奏混合（0 = 全是原伴奏，1 = 全是哈基米）。
"""
import numpy as np
from pedalboard import HighpassFilter, LowpassFilter, Pedalboard, Reverb

from . import synth
from .config import SR
from .lyrics import Syllable
from .notes import Note
from .voicebank import Voicebank

KICK = ("波", 55.0, 0.06, 0.0)      # (字, 音高, 时长, 共鸣移动)
SNARE = ("哈", 64.0, 0.08, 0.0)
HAT = ("西", 74.0, 0.03, 0.0)
CHANT = ("哈", "基", "米", None)     # 每四拍一轮，最后一拍停
CHANT_RANGE = (60.0, 72.0)          # 和弦声部落在 C4–C5，是声库本来的音区
BASS_CHARS = ("曼", "波")
BASS_RANGE = (55.0, 66.0)           # 贝斯落在 G3–F#4（196–370 Hz）。再低就落进男声说话的音区，不像哈基米了
BASS_MAX_DUR = 0.24
BASS_MIN_GAP = 0.3                  # 两个贝斯音至少隔这么久
SILENT_DB = -50.0
SURE = 0.72                         # 和弦把握度高于这个才唱完整的三和弦


def _db(x: np.ndarray) -> float:
    return 20 * np.log10(float(np.sqrt(np.mean(np.square(x)))) + 1e-9)


def _sing(notes: list[Note], chars, vb: Voicebank, n: int, seed: int,
          formant: float = 0.0) -> np.ndarray:
    """让声库把一串音符唱出来。chars 是一个字（全部用它）或和音符等长的字列表。"""
    if isinstance(chars, str):
        chars = [chars] * len(notes)
    pairs = [(x, c) for x, c in zip(notes, chars) if c in vb]
    if not pairs:
        return np.zeros(n, dtype=np.float32)
    phrases: list[list[Syllable]] = []
    cur: list[Syllable] = []
    for x, c in pairs:
        if cur and x.start - cur[-1].end > 0.3:
            phrases.append(cur)
            cur = []
        cur.append(Syllable(x.start, x.end, [x], c))
    if cur:
        phrases.append(cur)
    wav, _ = synth.synthesize(phrases, vb, n, orig_f0=None, transpose=0.0, vocal_rms=None,
                              dynamics=0.0, seed=seed, formant=formant, fold=False)
    return wav


def _one_shot(vb: Voicebank, spec: tuple[str, float, float, float]) -> np.ndarray:
    """预先渲染一个打击乐音色。"""
    char, pitch, dur, formant = spec
    if char not in vb:
        return np.zeros(0, dtype=np.float32)
    lead = 0.25                                   # 给辅音留出位置
    wav = _sing([Note(lead, lead + dur, pitch)], char, vb, int(0.8 * SR), seed=77, formant=formant)
    env = np.abs(wav)
    active = np.where(env > env.max() * 0.02)[0]
    if len(active) == 0:
        return np.zeros(0, dtype=np.float32)
    a, b = max(0, active[0] - 64), min(len(wav), active[-1] + 256)
    out = wav[a:b].copy()
    k = min(256, len(out) // 4)
    out[-k:] *= np.linspace(1, 0, k, dtype=np.float32)
    peak = np.abs(out).max()
    return out / peak if peak > 0 else out


# ---------------------------------------------------------------- 鼓
def drum_track(drums: np.ndarray, vb: Voicebank, n: int) -> tuple[np.ndarray, dict]:
    """drums: 单声道鼓轨。返回 (立体声 [2, n], 统计)。"""
    import librosa
    out = np.zeros((2, n), dtype=np.float32)
    if _db(drums) < SILENT_DB:
        return out, {}
    hop = 256
    env = librosa.onset.onset_strength(y=drums, sr=SR, hop_length=hop)
    onsets = librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=hop, backtrack=False,
                                        delta=0.2, wait=max(1, int(0.06 * SR / hop)))
    if len(onsets) == 0:
        return out, {}
    shots = {"kick": _one_shot(vb, KICK), "snare": _one_shot(vb, SNARE), "hat": _one_shot(vb, HAT)}
    pan = {"kick": 0.0, "snare": 0.0, "hat": 0.25}
    freqs = np.fft.rfftfreq(1024, 1 / SR)
    win = np.hanning(1024)
    strength = env[onsets]
    ref = np.percentile(strength, 90) + 1e-9
    count = {"kick": 0, "snare": 0, "hat": 0}
    for o, s in zip(onsets, strength):
        pos = int(o) * hop
        if pos < 1024 or pos + 1024 > len(drums):
            continue
        # 只看这一下「新出现」的能量（敲击后减敲击前），否则前一下底鼓的余音会把后面的都带成底鼓
        after = np.abs(np.fft.rfft(drums[pos: pos + 1024] * win)) ** 2
        before = np.abs(np.fft.rfft(drums[pos - 1024: pos] * win)) ** 2
        spec = np.maximum(after - before, 0.0)
        total = spec.sum() + 1e-12
        low = spec[freqs < 130].sum() / total
        high = spec[freqs >= 6000].sum() / total
        centroid = float((freqs * spec).sum() / total)
        kind = "kick" if low > 0.5 else ("hat" if (high > 0.2 or centroid > 4000) else "snare")
        shot = shots[kind]
        if len(shot) == 0:
            continue
        gain = float(np.clip(s / ref, 0.25, 1.0))
        start = max(0, pos - int(0.01 * SR))        # 辅音稍微提前一点，听感上才踩在拍子上
        end = min(n, start + len(shot))
        left, right = np.sqrt(0.5 * (1 - pan[kind])), np.sqrt(0.5 * (1 + pan[kind]))
        out[0, start:end] += shot[: end - start] * gain * left
        out[1, start:end] += shot[: end - start] * gain * right
        count[kind] += 1
    return out, count


# ---------------------------------------------------------------- 贝斯
def bass_track(bass_path, bass: np.ndarray, vb: Voicebank, n: int) -> tuple[np.ndarray, dict]:
    """bass: 单声道贝斯轨；bass_path 是它的 wav 文件（扒谱模型要读文件）。"""
    if _db(bass) < SILENT_DB:
        return np.zeros(n, dtype=np.float32), {}
    from .melody import GRID, transcribe
    events = transcribe(bass_path)
    if not events:
        return np.zeros(n, dtype=np.float32), {}
    # 贝斯是单线条：每个时刻取最响的那个音
    n_frames = int(n / SR / GRID) + 1
    amp = np.zeros(n_frames)
    who = np.full(n_frames, -1, dtype=int)
    for k, (s, e, p, a) in enumerate(events):
        if p > 64:          # 高于 E4 的不会是贝斯线
            continue
        i, j = int(s / GRID), min(n_frames, int(e / GRID))
        better = a > amp[i:j]
        amp[i:j][better] = a
        who[i:j][better] = k
    notes: list[Note] = []
    i = 0
    while i < n_frames:
        j = i
        while j < n_frames and who[j] == who[i]:
            j += 1
        if who[i] >= 0 and (j - i) * GRID >= 0.08:
            p = float(events[who[i]][2])
            while p < BASS_RANGE[0]:
                p += 12
            while p > BASS_RANGE[1]:
                p -= 12
            start = i * GRID
            # 扒谱模型常把一个长的贝斯音切成好几段，挨得太近的只算一个，不然「曼波曼波」会密得发乱
            if not notes or start - notes[-1].start >= BASS_MIN_GAP:
                # 每个音只唱短短一下，不拖长：拖长的低音正是「呻吟」的来源
                notes.append(Note(start, start + min((j - i) * GRID, BASS_MAX_DUR), p))
        i = j
    chars = [BASS_CHARS[k % len(BASS_CHARS)] for k in range(len(notes))]
    wav = _sing(notes, chars, vb, n, seed=31)
    return wav, {"bass_notes": len(notes)}


# ---------------------------------------------------------------- 和弦
_TEMPLATES = np.zeros((24, 12))
for _r in range(12):
    _TEMPLATES[_r, [_r, (_r + 4) % 12, (_r + 7) % 12]] = 1          # 大三和弦
    _TEMPLATES[12 + _r, [_r, (_r + 3) % 12, (_r + 7) % 12]] = 1     # 小三和弦
_TEMPLATES /= np.linalg.norm(_TEMPLATES, axis=1, keepdims=True)
_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def detect_chords(harmonic: np.ndarray, beat_src: np.ndarray, n: int
                  ) -> tuple[list[tuple[float, float, int, float]], float, np.ndarray]:
    """按拍子识别和弦。
    返回 ([(起点, 终点, 和弦编号 0–23, 把握度 0–1), ...], 速度 BPM, 每一拍的时刻)。
    """
    import librosa
    hop = 512
    tempo, beats = librosa.beat.beat_track(y=beat_src, sr=SR, hop_length=hop)
    tempo = float(np.atleast_1d(tempo)[0])
    times = librosa.frames_to_time(beats, sr=SR, hop_length=hop)
    total = n / SR
    if len(times) < 6 or not (50 <= tempo <= 220):      # 没有稳定的拍子（比如自由速度的钢琴曲）
        times = np.arange(0, total, 0.5)
        tempo = 0.0
    edges = np.unique(np.concatenate([[0.0], times[times > 0.05], [total]]))
    chroma = librosa.feature.chroma_cqt(y=harmonic, sr=SR, hop_length=2048)      # [12, 帧]
    ctimes = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=SR, hop_length=2048)
    env = librosa.feature.rms(y=harmonic, frame_length=4096, hop_length=2048)[0][: chroma.shape[1]]
    loud = env.max() + 1e-9

    scores, active = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (ctimes >= a) & (ctimes < b)
        if not m.any():
            scores.append(np.zeros(24))
            active.append(False)
            continue
        c = np.median(chroma[:, m], axis=1)
        c = c / (np.linalg.norm(c) + 1e-9)
        scores.append(_TEMPLATES @ c)
        active.append(float(env[m].mean()) > loud * 10 ** (-38 / 20))
    scores = np.array(scores)
    k = len(scores)
    if k == 0:
        return [], tempo, edges
    # 动态规划：换和弦要付出一点代价，避免每一拍都乱跳
    switch = 0.35
    best = scores[0].copy()
    back = np.zeros((k, 24), dtype=int)
    for t in range(1, k):
        stay = best
        jump = best.max() - switch
        back[t] = np.where(stay >= jump, np.arange(24), int(best.argmax()))
        best = np.maximum(stay, jump) + scores[t]
    path = np.zeros(k, dtype=int)
    path[-1] = int(best.argmax())
    for t in range(k - 1, 0, -1):
        path[t - 1] = back[t, path[t]]

    raw: list[list] = []          # [起点, 终点, 和弦, 各拍得分]
    for t in range(k):
        if not active[t]:
            continue
        a, b, c = float(edges[t]), float(edges[t + 1]), int(path[t])
        if raw and raw[-1][2] == c and abs(raw[-1][1] - a) < 1e-6:
            raw[-1][1] = b
            raw[-1][3].append(float(scores[t, c]))
        else:
            raw.append([a, b, c, [float(scores[t, c])]])
    # 把握度：三和弦模板和实际音级分布的相似度（1 = 完全吻合）
    chords = [(a, b, c, float(np.mean(s))) for a, b, c, s in raw]
    return chords, tempo, edges


def _voicing(chord: int, prev: list[float] | None, sure: bool = True) -> list[float]:
    """把和弦的三个音排进 CHANT_RANGE，并尽量让每个声部少动（声部进行平滑）。

    没把握时不唱三音（大小调一旦判错，三音和原曲差半音，会很难听），
    改成根音 + 五音 + 根音，这三个音不管大小调都不会撞。
    """
    root = chord % 12
    third = (root + (4 if chord < 12 else 3)) % 12 if sure else root
    pcs = [root, third, (root + 7) % 12]
    lo, hi = CHANT_RANGE

    def place(pc: int, near: float) -> float:
        cands = [p for p in range(int(lo) - 2, int(hi) + 3) if p % 12 == pc]
        return float(min(cands, key=lambda p: abs(p - near)))

    if prev is None:
        return sorted(place(pc, (lo + hi) / 2) for pc in pcs)
    best, best_cost = None, 1e9
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        cand = [place(pcs[perm[v]], prev[v]) for v in range(3)]
        cost = sum(abs(c - p) for c, p in zip(cand, prev))
        if cost < best_cost:
            best, best_cost = cand, cost
    return best


def chant_track(chords: list[tuple[float, float, int, float]], edges: np.ndarray,
                vb: Voicebank, n: int) -> tuple[np.ndarray, int]:
    """三个声部按拍子齐唱「哈 · 基 · 米 ·（停）」，音高取当前和弦的三个音。
    每个字都很短，唱完就停，不拖长音。返回 (立体声 [2, n], 唱了多少拍)。
    """
    out = np.zeros((2, n), dtype=np.float32)
    if not chords:
        return out, 0
    voices: list[list[Note]] = [[], [], []]
    chars: list[str] = []
    prev = None
    current = -1
    step = 0
    for a, b in zip(edges[:-1], edges[1:]):
        mid = (a + b) / 2
        idx = next((i for i, c in enumerate(chords) if c[0] <= mid < c[1]), None)
        if idx is None:
            step = 0            # 和声停了，下次从「哈」重新开始
            continue
        if idx != current:
            prev = _voicing(chords[idx][2], prev, chords[idx][3] >= SURE)
            current = idx
        char = CHANT[step % len(CHANT)]
        step += 1
        if char is None:
            continue
        beat = b - a
        dur = min(0.85 * beat, 0.38) if char == "米" else min(0.5 * beat, 0.2)
        for v in range(3):
            voices[v].append(Note(a, a + dur, prev[v]))
        chars.append(char)
    for v, pan in zip(range(3), (-0.45, 0.0, 0.45)):
        wav = _sing(voices[v], chars, vb, n, seed=50 + v)
        out[0] += wav * np.sqrt(0.5 * (1 - pan))
        out[1] += wav * np.sqrt(0.5 * (1 + pan))
    return out, len(chars)


# ---------------------------------------------------------------- 汇总
def build(stems: dict[str, np.ndarray], bass_path, vb: Voicebank, n: int) -> tuple[np.ndarray, dict]:
    """stems 里要有 drums / bass / other（立体声 [2, n]）。返回 (哈基米伴奏 [2, n], 统计)。"""
    info: dict = {}
    drums, bass, other = (stems[k].mean(0)[:n] for k in ("drums", "bass", "other"))
    parts = []

    d, cnt = drum_track(drums, vb, n)
    if cnt and _db(d) > -80:
        d *= 10 ** ((_db(drums) - _db(d)) / 20)
        d = Pedalboard([HighpassFilter(40)])(d, SR)
        parts.append(d)
        info["drum_hits"] = cnt

    b, binfo = bass_track(bass_path, bass, vb, n)
    if binfo and _db(b) > -80:
        b *= 10 ** ((_db(bass) - _db(b)) / 20)
        b = Pedalboard([LowpassFilter(4000)])(b[None, :], SR)[0]
        parts.append(np.stack([b, b]))
        info.update(binfo)

    if _db(other) > SILENT_DB:
        beat_src = drums if _db(drums) > SILENT_DB else other
        chords, tempo, edges = detect_chords(other + 0.5 * bass, beat_src, n)
        p, beats_sung = chant_track(chords, edges, vb, n)
        if beats_sung and _db(p) > -80:
            # 齐唱要退到主唱后面：比原曲的和声乐器再轻一点，略压高频，加一点空间感
            p *= 10 ** ((_db(other) - 3.0 - _db(p.mean(0))) / 20)
            p = Pedalboard([LowpassFilter(7000),
                            Reverb(room_size=0.4, damping=0.6, wet_level=0.12, dry_level=0.9)])(p, SR)
            parts.append(p)
            info["chords"] = len(chords)
            info["chant_beats"] = beats_sung
            info["tempo"] = round(tempo, 1)
            info["chord_confidence"] = round(float(np.mean([x[3] for x in chords])), 2)
            info["chords_sure"] = int(sum(x[3] >= SURE for x in chords))
            info["progression"] = " ".join(
                _NAMES[c % 12] + ("" if c < 12 else "m") + ("" if conf >= SURE else "?")
                for _, _, c, conf in chords[:12])

    if not parts:
        return np.zeros((2, n), dtype=np.float32), info
    return np.sum(parts, axis=0).astype(np.float32), info
