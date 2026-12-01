"""音符提取：调用 openvpi/GAME，把人声转成（起点、终点、音高）列表。"""
import csv
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import GAME_MODEL, GAME_REPO


def game_available() -> bool:
    return (GAME_REPO / "infer.py").exists() and GAME_MODEL.exists()


@dataclass
class Note:
    start: float   # 秒
    end: float     # 秒
    pitch: float   # MIDI 音高，可带小数
    slur: bool = False   # True 表示和前一个音是同一个字（转音），不重新咬字

    @property
    def dur(self) -> float:
        return self.end - self.start


def extract_notes(vocal_wav: Path, out_dir: Path, language: str = "zh") -> list[Note]:
    """vocal_wav 为人声 wav 文件。结果缓存为 out_dir/notes.csv。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    cached = out_dir / "notes.csv"
    if not cached.exists():
        tmp = out_dir / "game_out"
        if tmp.exists():
            shutil.rmtree(tmp)
        cmd = [
            sys.executable, "infer.py", "extract", str(vocal_wav.resolve()),
            "-m", str(GAME_MODEL),
            "-l", language,
            "--output-formats", "csv",
            "--pitch-format", "number",
            "--output-dir", str(tmp.resolve()),
        ]
        proc = subprocess.run(cmd, cwd=str(GAME_REPO), capture_output=True, text=True,
                              encoding="utf-8", errors="ignore")
        if proc.returncode != 0:
            raise RuntimeError(f"GAME 音符提取失败：\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}")
        produced = list(tmp.rglob("*.csv"))
        if not produced:
            raise RuntimeError(f"GAME 没有输出结果：\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
        shutil.copy(produced[0], cached)
    return read_notes_csv(cached)


def detect_onsets(wav: np.ndarray, sr: int, hop: int, delta: float = 0.2) -> np.ndarray:
    """咬字起点检测（频谱突变）。返回帧序号数组。"""
    import librosa
    env = librosa.onset.onset_strength(y=wav, sr=sr, hop_length=hop)
    wait = max(1, int(round(0.08 * sr / hop)))
    return librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=hop,
                                      backtrack=False, delta=delta, wait=wait)


def segment_notes(f0: np.ndarray, rms: np.ndarray, thop: float,
                  min_dur: float = 0.07, pitch_jump: float = 0.8,
                  dip_db: float = 7.0, onsets: np.ndarray | None = None) -> list[Note]:
    """内置的音符切分：只用音高曲线、响度包络和咬字起点，不依赖外部模型。

    规则：有声段内，音高持续偏离当前音符超过 pitch_jump 半音就切一刀；
    同一音高上出现明显的响度凹陷或咬字起点（重新咬字）也切一刀。
    f0 与 rms 帧数相同，帧移为 thop 秒；onsets 为咬字起点的帧序号。
    """
    n = min(len(f0), len(rms))
    f0, rms = f0[:n], rms[:n]
    midi = np.where(f0 > 0, 69 + 12 * np.log2(np.maximum(f0, 1e-3) / 440.0), np.nan)
    voiced = f0 > 0
    # 补上 3 帧以内的小空洞
    idx = np.arange(n)
    if voiced.any():
        filled = np.interp(idx, idx[voiced], midi[voiced])
        gap = ~voiced
        run_start = None
        for i in range(n + 1):
            if i < n and gap[i]:
                run_start = i if run_start is None else run_start
            elif run_start is not None:
                if i - run_start <= 3 and run_start > 0 and i < n:
                    voiced[run_start:i] = True
                    midi[run_start:i] = filled[run_start:i]
                run_start = None
    db = 20 * np.log10(np.maximum(rms, 1e-6))
    hold = max(2, int(round(0.045 / thop)))      # 偏离要持续这么多帧才算换音
    min_frames = max(2, int(round(min_dur / thop)))

    bounds: list[tuple[int, int]] = []
    slur_starts: set[int] = set()
    i = 0
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j < n and voiced[j]:
            j += 1
        # [i, j) 是一个有声段，在里面找切点
        cuts = [i]
        pitch_cuts: set[int] = set()   # 只因音高变化而切的点
        cur = i
        k = i + 1
        while k < j:
            ref = np.median(midi[cur:k]) if k - cur >= 3 else midi[cur]
            if k + hold <= j and np.all(np.abs(midi[k:k + hold] - ref) > pitch_jump) \
                    and np.ptp(midi[k:k + hold]) < 1.5 and k - cur >= 2:
                cuts.append(k)
                pitch_cuts.add(k)
                cur = k
                k += hold
                continue
            k += 1
        # 响度凹陷：局部最小值比两侧峰值都低 dip_db
        seg_db = db[i:j]
        w = max(2, int(round(0.06 / thop)))
        for m in range(w, len(seg_db) - w):
            if seg_db[m] == seg_db[max(0, m - w):m + w + 1].min():
                left = seg_db[max(0, m - 3 * w):m].max()
                right = seg_db[m + 1:m + 3 * w + 1].max()
                if left - seg_db[m] > dip_db and right - seg_db[m] > dip_db:
                    cuts.append(i + m)
                    pitch_cuts.discard(i + m)
        # 咬字起点：离已有切点足够远才采纳，避免和音高切点重复
        if onsets is not None:
            near = int(round(0.07 / thop))
            for o in onsets:
                o = int(o)
                close = [c for c in cuts if abs(o - c) <= near]
                if close:
                    # 音高切点旁边正好有咬字起点：这是真的换字，不是转音
                    for c in close:
                        pitch_cuts.discard(c)
                elif i + min_frames <= o <= j - min_frames:
                    cuts.append(o)
        else:
            pitch_cuts.clear()   # 没有咬字信息时退回旧行为：音高一变就算换字
        cuts = sorted(set(cuts)) + [j]
        for a, b in zip(cuts[:-1], cuts[1:]):
            bounds.append((a, b))
            if a in pitch_cuts:
                slur_starts.add(a)
        i = j

    # 太短的并进相邻的音符（优先并给音高更接近的一侧）
    merged: list[list[int]] = []
    for a, b in bounds:
        if merged and merged[-1][1] == a and (b - a < min_frames or merged[-1][1] - merged[-1][0] < min_frames):
            pa = np.nanmedian(midi[merged[-1][0]:merged[-1][1]])
            pb = np.nanmedian(midi[a:b])
            if abs(pa - pb) < 2.5 or b - a < min_frames // 2 + 1:
                merged[-1][1] = b
                continue
        merged.append([a, b])

    notes: list[Note] = []
    for a, b in merged:
        if b - a < min_frames:
            continue
        lo = a + (b - a) // 5
        hi = max(lo + 1, b - (b - a) // 5)
        notes.append(Note(a * thop, b * thop, float(np.nanmedian(midi[lo:hi])), a in slur_starts))
    return notes


def clean_notes(notes: list[Note], rms: np.ndarray, thop: float,
                quiet_db: float = 18.0, far_semitones: float = 14.0
                ) -> tuple[list[Note], list[Note]]:
    """丢掉不可靠的音符：比正常响度轻很多的（伴奏串音、气声），和音高离谱的（检测错误）。

    返回 (留下的音符, 丢掉的音符)。
    """
    if len(notes) < 8:
        return notes, []
    level = []
    for n in notes:
        a = int(n.start / thop)
        b = max(a + 1, int(n.end / thop))
        seg = rms[a:b]
        level.append(20 * np.log10(float(np.sqrt(np.mean(seg ** 2))) + 1e-9) if len(seg) else -120.0)
    level = np.array(level)
    pitch = np.array([n.pitch for n in notes])
    dur = np.array([n.dur for n in notes])
    order = np.argsort(pitch)
    cum = np.cumsum(dur[order])
    med_pitch = float(pitch[order][np.searchsorted(cum, cum[-1] / 2)])
    med_level = float(np.median(level))
    keep = (level > med_level - quiet_db) & (np.abs(pitch - med_pitch) < far_semitones)
    kept = [n for n, k in zip(notes, keep) if k]
    # 丢掉一个音符后，紧跟它的转音没有了「前一个字」，改成新起一个字
    for i, n in enumerate(kept):
        if n.slur and (i == 0 or n.start - kept[i - 1].end > 0.03):
            kept[i] = Note(n.start, n.end, n.pitch, False)
    return kept, [n for n, k in zip(notes, keep) if not k]


def read_notes_csv(path: Path) -> list[Note]:
    notes: list[Note] = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        keys = {k.lower().strip(): v for k, v in row.items()}
        pitch = keys.get("pitch") or keys.get("note") or keys.get("midi")
        if pitch in (None, "", "rest"):
            continue
        try:
            p = float(pitch)
        except ValueError:
            continue
        start = float(keys.get("onset") or keys.get("start") or 0.0)
        if "offset" in keys or "end" in keys:
            end = float(keys.get("offset") or keys.get("end"))
        else:
            end = start + float(keys.get("duration") or keys.get("dur"))
        if end > start and p > 0:
            notes.append(Note(start, end, p))
    notes.sort(key=lambda n: n.start)
    return notes
