"""分析一段参考作品：分离人声，量出音符长短、音高走法、强弱和人声占比，并画图。

    .venv\\Scripts\\python tools\\analyze_ref.py 参考.mp4
"""
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from hachimi import notes as notes_mod  # noqa: E402
from hachimi.audio import frame_rms, load_audio, rms_db, save_wav  # noqa: E402
from hachimi.config import HOP, SR, THOP, WORK  # noqa: E402
from hachimi.pitch import extract_f0, hz_to_midi  # noqa: E402
from hachimi.separate import separate  # noqa: E402
from hachimi.vocoder import wav_to_mel  # noqa: E402


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    src = Path(sys.argv[1])
    out = WORK / "ref"
    out.mkdir(parents=True, exist_ok=True)
    mix = load_audio(src)
    if (out / "vocals.wav").exists():
        vocals, inst = load_audio(out / "vocals.wav"), load_audio(out / "inst.wav")
    else:
        vocals, inst = separate(mix)
        save_wav(out / "vocals.wav", vocals)
        save_wav(out / "inst.wav", inst)
    v = vocals.mean(0)
    f0 = extract_f0(v)
    rms = frame_rms(v, HOP, 2048)
    onsets = notes_mod.detect_onsets(v, SR, HOP)
    notes = notes_mod.segment_notes(f0, rms, THOP, onsets=onsets)
    midi = hz_to_midi(f0)

    durs = np.array([n.dur for n in notes])
    gaps = np.array([b.start - a.end for a, b in zip(notes[:-1], notes[1:])])
    within, slopes = [], []
    for n in notes:
        a, b = int(n.start / THOP), int(n.end / THOP)
        seg = midi[a:b][f0[a:b] > 0]
        if len(seg) >= 6:
            core = seg[len(seg) // 5: len(seg) - len(seg) // 5]
            within.append(float(np.std(core) * 100))
            slopes.append(float((core[-1] - core[0]) * 100))
    stats = {
        "时长秒": round(mix.shape[1] / SR, 2),
        "人声有声比例": round(float(np.mean(f0 > 0)), 3),
        "音符数": len(notes),
        "每秒音符数": round(len(notes) / (mix.shape[1] / SR), 2),
        "音符时长_中位数ms": round(float(np.median(durs)) * 1000),
        "音符时长_10到90分位ms": [round(float(np.percentile(durs, 10)) * 1000),
                             round(float(np.percentile(durs, 90)) * 1000)],
        "音符间隔_中位数ms": round(float(np.median(gaps)) * 1000) if len(gaps) else None,
        "连唱比例_间隔小于60ms": round(float(np.mean(gaps < 0.06)), 2) if len(gaps) else None,
        "音符内音高起伏_中位数音分": round(float(np.median(within)), 1) if within else None,
        "音符内音高起伏_90分位音分": round(float(np.percentile(within, 90)), 1) if within else None,
        "音高范围_MIDI": [round(float(np.percentile([n.pitch for n in notes], 5)), 1),
                       round(float(np.percentile([n.pitch for n in notes], 95)), 1)],
        "音高中位数_MIDI": round(float(np.median([n.pitch for n in notes])), 1),
        "音符音高偏离整半音_中位数音分": round(float(np.median(
            [abs(n.pitch - round(n.pitch)) * 100 for n in notes])), 1),
        "人声响度dB": round(rms_db(v[np.abs(v) > 1e-4]), 1),
        "伴奏响度dB": round(rms_db(inst.mean(0)), 1),
        "人声逐帧频谱波动_低频": None,
    }
    mel = wav_to_mel(v)
    voiced = (f0[:len(mel)] > 0)
    d = np.abs(np.diff(mel, axis=0))
    both = voiced[1:len(d) + 1] & voiced[:len(d)]
    stats["人声逐帧频谱波动_低频"] = round(float(d[both][:, :40].mean()), 3)
    stats["人声逐帧频谱波动_高频"] = round(float(d[both][:, 70:].mean()), 3)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    (out / "notes.json").write_text(json.dumps(
        [[round(n.start, 3), round(n.end, 3), round(n.pitch, 2)] for n in notes]), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False
    total = mix.shape[1] / SR
    span = 6.0
    k = int(np.ceil(total / span))
    for part in range(k):
        t0, t1 = part * span, min(total, (part + 1) * span)
        a, b = int(t0 / THOP), int(t1 / THOP)
        fig, ax = plt.subplots(3, 1, figsize=(16, 10), sharex=True)
        ax[0].imshow(mel[a:b].T, origin="lower", aspect="auto", cmap="magma", vmin=-9, vmax=1,
                     extent=[t0, t1, 0, 128])
        ax[0].set_title("人声频谱")
        t = np.arange(a, b) * THOP
        seg = midi[a:b].copy()
        seg[f0[a:b] <= 0] = np.nan
        ax[1].plot(t, seg, lw=1.2)
        for n in notes:
            if t0 <= n.start < t1:
                ax[1].hlines(n.pitch, n.start, n.end, color="red", lw=2, alpha=0.5)
                ax[1].axvline(n.start, color="gray", lw=0.4)
        ax[1].set_title("音高曲线（蓝）与切出的音符（红）")
        ax[1].grid(alpha=0.3)
        ax[2].plot(t, 20 * np.log10(np.maximum(rms[a:b], 1e-5)))
        ax[2].set_title("人声响度（dB）")
        ax[2].set_ylim(-60, 0)
        ax[2].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / f"ref_{part}.png", dpi=75)
        plt.close(fig)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
