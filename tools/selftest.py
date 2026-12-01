"""自测：不需要任何歌曲文件。

1. 用《小星星》的音符直接合成一段哈基米人声（检验合成模块）；
2. 配上自造的简单伴奏，当作一首「歌」；
3. 把这首歌丢进完整流程，看提取出的音符和标准答案差多少（检验分离与旋律提取）。

    .venv\\Scripts\\python tools\\selftest.py
"""
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from hachimi import lyrics, synth, verify  # noqa: E402
from hachimi.audio import save_wav  # noqa: E402
from hachimi.config import SR, WORK  # noqa: E402
from hachimi.notes import Note  # noqa: E402
from hachimi.pipeline import Options, make  # noqa: E402
from hachimi.voicebank import Voicebank  # noqa: E402

BEAT = 0.5
TUNE = "C C G G A A G2 | F F E E D D C2 | G G F F E E D2 | G G F F E E D2 | C C G G A A G2 | F F E E D D C2"
PITCH = {"C": 60, "D": 62, "E": 64, "F": 65, "G": 67, "A": 69}
CHORDS = [[48, 60, 64, 67], [53, 60, 65, 69], [48, 60, 64, 67], [55, 59, 62, 67]]  # C F C G


def melody(offset: float = 1.0, shift: int = 0) -> list[Note]:
    notes, t = [], offset
    for tok in TUNE.replace("|", " ").split():
        beats = 2 if tok.endswith("2") else 1
        dur = beats * BEAT
        notes.append(Note(t, t + dur - 0.06, PITCH[tok[0]] + shift))
        t += dur
    return notes


def accompaniment(n: int) -> np.ndarray:
    t = np.arange(n) / SR
    out = np.zeros(n, dtype=np.float32)
    bar = 4 * BEAT
    for i in range(int(n / SR / bar) + 1):
        chord = CHORDS[i % len(CHORDS)]
        a, b = int(i * bar * SR), min(n, int((i + 1) * bar * SR))
        if a >= n:
            break
        tt = t[a:b] - t[a]
        env = np.minimum(1, tt / 0.02) * np.exp(-tt * 0.8)
        for m in chord:
            f = 440 * 2 ** ((m - 69) / 12)
            out[a:b] += 0.05 * env * (np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(4 * np.pi * f * tt))
    rng = np.random.default_rng(0)
    for k in range(int(n / SR / BEAT)):
        a = int(k * BEAT * SR)
        seg = min(n - a, int(0.15 * SR))
        tt = np.arange(seg) / SR
        out[a:a + seg] += 0.25 * np.sin(2 * np.pi * (50 + 80 * np.exp(-tt * 40)) * tt) * np.exp(-tt * 25)
        h = min(n - a, int(0.04 * SR))
        out[a:a + h] += 0.03 * rng.standard_normal(h).astype(np.float32) * np.exp(-np.arange(h) / SR * 90)
    return np.stack([out, out])


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    out_dir = WORK / "selftest"
    out_dir.mkdir(parents=True, exist_ok=True)
    vb = Voicebank("default")
    truth = melody(shift=7)          # 往上移到声库舒服的音区
    n = int((truth[-1].end + 1.5) * SR)

    print("== 第 1 步：直接合成 ==")
    phrases = lyrics.assign_lyrics(truth, vb.chars, capacity=vb.capacities)
    print(lyrics.lyrics_text(phrases))
    vocal, f0 = synth.synthesize(phrases, vb, n, orig_f0=None, transpose=0)
    save_wav(out_dir / "direct_vocal.wav", vocal)
    rep = verify.pitch_report(vocal, f0, phrases)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    verify.plot_compare(out_dir / "direct.png", None, vocal, f0, phrases, 0.0, 14.0)

    print("== 第 2 步：拼成一首歌 ==")
    inst = accompaniment(n)
    song = inst + 0.6 * np.stack([vocal, vocal])
    song_path = out_dir / "selftest_song.wav"
    save_wav(song_path, song)

    print("== 第 3 步：完整流程 ==")
    report = make(song_path, Options(duration=0, start=0.0))
    raw = json.loads((Path(report["work_dir"]) / "notes_used.json").read_text(encoding="utf-8"))
    got = [Note(*x) for x in raw]
    hit, onset_err, pitch_err = 0, [], []
    for g in truth:
        cands = [x for x in got if min(x.end, g.end) - max(x.start, g.start) > 0.3 * g.dur]
        if not cands:
            continue
        best = max(cands, key=lambda x: min(x.end, g.end) - max(x.start, g.start))
        d = best.pitch - g.pitch
        pitch_err.append(d)
        onset_err.append(best.start - g.start)
        if abs(d) < 0.5:
            hit += 1
    print(f"标准答案 {len(truth)} 个音，提取到 {len(got)} 个，音高正确 {hit} 个")
    if onset_err:
        print(f"起点误差中位数 {np.median(np.abs(onset_err)) * 1000:.0f} ms，"
              f"音高误差中位数 {np.median(np.abs(pitch_err)):.2f} 半音")
    print(report["lyrics"])
    report.pop("lyrics")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
