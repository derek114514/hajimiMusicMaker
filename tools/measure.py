"""量一段人声的「自然度」指标，用来和原声对照：
频谱逐帧波动（越接近原声越不像合成器）、音符内音高起伏、音符时长分布。

    .venv\\Scripts\\python tools\\measure.py a.wav b.wav ...
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from hachimi import notes as notes_mod  # noqa: E402
from hachimi.audio import frame_rms, load_audio  # noqa: E402
from hachimi.config import HOP, SR, THOP  # noqa: E402
from hachimi.pitch import extract_f0, hz_to_midi  # noqa: E402
from hachimi.vocoder import wav_to_mel  # noqa: E402


def measure(path: Path) -> dict:
    v = load_audio(path, mono=True)
    f0 = extract_f0(v)
    mel = wav_to_mel(v)
    n = min(len(f0), len(mel))
    f0, mel = f0[:n], mel[:n]
    voiced = f0 > 0
    d = np.abs(np.diff(mel, axis=0))
    both = voiced[1:] & voiced[:-1]
    rms = frame_rms(v, HOP, 2048)[:n]
    notes = notes_mod.segment_notes(f0, rms, THOP, onsets=notes_mod.detect_onsets(v, SR, HOP))
    midi = hz_to_midi(f0)
    within = []
    for x in notes:
        a, b = int(x.start / THOP), int(x.end / THOP)
        seg = midi[a:b][f0[a:b] > 0]
        if len(seg) >= 6:
            core = seg[len(seg) // 5: len(seg) - len(seg) // 5]
            within.append(np.std(core) * 100)
    # 持续元音里的波动：只看音高稳定（相邻帧变化 < 20 音分）的帧，排除换字带来的变化
    steady = both & (np.abs(np.diff(midi)) < 0.2)
    db = 20 * np.log10(np.maximum(rms, 1e-6))
    return {
        "文件": path.name,
        "频谱波动_低频": round(float(d[both][:, :40].mean()), 3),
        "频谱波动_高频": round(float(d[both][:, 70:].mean()), 3),
        "稳态波动_低频": round(float(d[steady][:, :40].mean()), 3),
        "稳态波动_高频": round(float(d[steady][:, 70:].mean()), 3),
        "音符内音高起伏_音分": round(float(np.median(within)), 1) if within else None,
        "响度逐帧变化_dB": round(float(np.abs(np.diff(db))[both].mean()), 2),
        "音符数": len(notes),
    }


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    rows = [measure(Path(p)) for p in sys.argv[1:]]
    keys = list(rows[0])
    for k in keys:
        print(f"{k:　<12}" + "".join(f"{str(r[k]):>28}" for r in rows))
