"""纯音乐的主旋律提取：没有人声可跟时，从乐器里找出主旋律。

做法：先用多乐器扒谱模型（Spotify basic-pitch）把所有音符都识别出来，
再取「最高线」——每个时刻在够响的音符里取最高的那个，这通常就是主旋律。
旋律停顿时最高线会掉到伴奏的低音上，所以再按音区把明显偏低的滤掉。
"""
import contextlib
import io
import logging
from pathlib import Path

import numpy as np

from .notes import Note

GRID = 0.01            # 时间网格（秒）
MIN_NOTE = 0.06        # 短于这个的不算一个音
REGISTER_BELOW = 12.0  # 比主旋律音区中心低这么多半音以上的，当作伴奏


def transcribe(wav_path: Path) -> list[tuple[float, float, int, float]]:
    """返回全部音符 [(起点, 终点, MIDI 音高, 强度)]。"""
    logging.disable(logging.WARNING)       # 这个库导入时会刷几条无关的警告
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            from basic_pitch.inference import predict
            _, _, events = predict(str(wav_path), minimum_note_length=58,
                                   onset_threshold=0.5, frame_threshold=0.3)
    finally:
        logging.disable(logging.NOTSET)
    return sorted((float(s), float(e), int(p), float(a)) for s, e, p, a, _ in events)


def _skyline(events, n_frames: int, floor: float | None) -> np.ndarray:
    """每一帧选出的音符序号，没有则为 -1。"""
    amax = np.zeros(n_frames)
    for s, e, p, a in events:
        if floor is not None and p < floor:
            continue
        i, j = int(s / GRID), min(n_frames, int(e / GRID))
        amax[i:j] = np.maximum(amax[i:j], a)
    best_pitch = np.full(n_frames, -1.0)
    best = np.full(n_frames, -1, dtype=int)
    for k, (s, e, p, a) in enumerate(events):
        if floor is not None and p < floor:
            continue
        i, j = int(s / GRID), min(n_frames, int(e / GRID))
        ok = (a >= 0.5 * amax[i:j]) & (p > best_pitch[i:j])
        best_pitch[i:j][ok] = p
        best[i:j][ok] = k
    return best


def extract_melody(wav_path: Path, duration: float) -> list[Note]:
    events = transcribe(wav_path)
    if not events:
        return []
    n_frames = int(duration / GRID) + 1
    first = _skyline(events, n_frames, None)
    chosen = first[first >= 0]
    if len(chosen) == 0:
        return []
    center = float(np.median([events[k][2] for k in chosen]))     # 按时间加权的音区中心
    best = _skyline(events, n_frames, center - REGISTER_BELOW)

    raw: list[Note] = []
    i = 0
    while i < n_frames:
        j = i
        while j < n_frames and best[j] == best[i]:
            j += 1
        if best[i] >= 0 and (j - i) * GRID >= MIN_NOTE:
            raw.append(Note(i * GRID, j * GRID, float(events[best[i]][2])))
        i = j
    return sustain(drop_dips(raw, center))


def drop_dips(notes: list[Note], center: float, below: float = 7.0, alpha: float = 0.25) -> list[Note]:
    """旋律停顿时，最高线会掉到伴奏的和弦音上。这里跟踪「当前旋律在哪个音区」，
    比它突然低 7 个半音以上的音当作伴奏丢掉。旋律自己一级一级往下走不受影响，
    因为音区会跟着慢慢下移。
    """
    kept: list[Note] = []
    register = center
    for n in notes:
        if n.pitch < register - below:
            continue
        kept.append(n)
        register += alpha * (n.pitch - register)
    return kept


def sustain(notes: list[Note], max_gap: float = 0.8, max_dur: float = 3.0) -> list[Note]:
    """钢琴、拨弦这类乐器弹下去就开始衰减，识别出的音符会提前结束；
    但唱歌应该把音拖到下一个音开始。间隔不大时把前一个音延长过去。
    """
    out: list[Note] = []
    for i, n in enumerate(notes):
        end = n.end
        if i + 1 < len(notes):
            nxt = notes[i + 1].start
            if 0 < nxt - n.end <= max_gap:
                end = min(nxt, n.start + max_dur)
        out.append(Note(n.start, max(end, n.end), n.pitch))
    return out
