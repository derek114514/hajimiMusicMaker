"""诊断高潮处嘶哑 / 卡顿：
1. 同一个采样升调 0 / +4 / +8 / +12 / +16 半音后的频谱和「谐波清晰度」；
2. 某次生成里每个字的升调幅度、是否被提前截断、人声峰值。

    .venv\\Scripts\\python tools\\diagnose.py work\\某次生成的文件夹
"""
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from hachimi.audio import load_audio  # noqa: E402
from hachimi.config import MEL_FLOOR, N_MELS, SR, THOP, WORK  # noqa: E402
from hachimi.pitch import extract_f0, hz_to_midi, midi_to_hz  # noqa: E402
from hachimi.vocoder import render, wav_to_mel  # noqa: E402
from hachimi.voicebank import A_THOP, Voicebank  # noqa: E402


def harmonic_clarity(wav: np.ndarray, f0: float) -> float:
    """谐波峰与谐波之间谷底的能量差（dB）。越大越干净，越小越嘶哑。只看 1–5 kHz。"""
    n = 4096
    if len(wav) < n:
        return float("nan")
    mid = len(wav) // 2
    seg = wav[mid - n // 2: mid + n // 2] * np.hanning(n)
    spec = 20 * np.log10(np.abs(np.fft.rfft(seg)) + 1e-9)
    freqs = np.fft.rfftfreq(n, 1 / SR)
    peaks, valleys = [], []
    k = 1
    while k * f0 < 5000:
        if k * f0 > 1000:
            pk = (freqs > k * f0 - f0 * 0.12) & (freqs < k * f0 + f0 * 0.12)
            vl = (freqs > (k + 0.5) * f0 - f0 * 0.12) & (freqs < (k + 0.5) * f0 + f0 * 0.12)
            if pk.any() and vl.any():
                peaks.append(spec[pk].max())
                valleys.append(spec[vl].mean())
        k += 1
    return float(np.mean(peaks) - np.mean(valleys)) if peaks else float("nan")


def shift_test(vb: Voicebank, chars=("米", "豆", "哈", "波")) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    shifts = [-5, 0, 4, 8, 12, 16]
    fig, axes = plt.subplots(len(chars), len(shifts), figsize=(3.2 * len(shifts), 2.6 * len(chars)), squeeze=False)
    print("升调测试：谐波清晰度（dB，越大越干净）")
    for r, ch in enumerate(chars):
        s = vb[ch]
        # 元音部分原速播放，拼到 0.5 秒
        v0 = int(s.consonant / A_THOP)
        vowel = s.mel[v0:]
        T = int(0.5 / THOP)
        idx = np.linspace(0, len(vowel) - 1, T)
        i0 = np.floor(idx).astype(int)
        i1 = np.minimum(i0 + 1, len(vowel) - 1)
        w = (idx - i0)[:, None]
        mel = vowel[i0] * (1 - w) + vowel[i1] * w
        row = []
        for c, sh in enumerate(shifts):
            hz = float(midi_to_hz(s.pitch_midi + sh))
            wav = render(mel, np.full(T, hz, dtype=np.float32))
            hc = harmonic_clarity(wav, hz)
            row.append(f"{sh:+d}:{hc:5.1f}")
            m = wav_to_mel(wav)
            axes[r, c].imshow(m.T, origin="lower", aspect="auto", cmap="magma", vmin=-9, vmax=1)
            axes[r, c].set_title(f"{ch} {sh:+d} 半音  清晰度 {hc:.1f}", fontsize=9)
            axes[r, c].axis("off")
        print(f"  {ch}（自身音高 {s.pitch_midi:.1f}）  " + "  ".join(row))
    fig.tight_layout()
    fig.savefig(WORK / "diagnose_shift.png", dpi=70)


def run_report(work: Path, vb: Voicebank) -> None:
    from hachimi import lyrics, synth
    from hachimi.notes import Note
    raw = json.loads((work / "notes_used.json").read_text(encoding="utf-8"))
    notes = [Note(*x) for x in raw]
    phrases = lyrics.assign_lyrics(notes, vb.chars, capacity=vb.capacities)
    rep = json.loads((work / "report.json").read_text(encoding="utf-8"))
    tr = rep["transpose"]
    print(f"\n本次生成：{len(notes)} 个音符 → {sum(len(p) for p in phrases)} 个字，移调 {tr:+d}")
    shifts, cut, short = [], 0, 0
    for p in phrases:
        for s in p:
            smp = vb[s.char]
            top = max(n.pitch for n in s.notes) + tr
            shifts.append(top - smp.pitch_midi)
            if s.dur > smp.capacity:
                cut += 1
                print(f"    超出可撑时长：{s.char} 在 {s.start:.2f}s，要唱 {s.dur:.2f}s，采样元音只有 {smp.vowel:.2f}s")
            if s.dur < 0.12:
                short += 1
    shifts = np.array(shifts)
    print(f"每个字相对采样自身的升调幅度：中位数 {np.median(shifts):+.1f}，最大 {shifts.max():+.1f}，"
          f"超过 +7 半音的占 {np.mean(shifts > 7):.0%}，超过 +10 的占 {np.mean(shifts > 10):.0%}")
    print(f"需要拉伸超过 2.5 倍的字：{cut} 个；短于 0.12 秒的字：{short} 个")
    v = load_audio(work / "hachimi_vocal.wav", mono=True)
    print(f"纯人声峰值 {np.abs(v).max():.3f}，超过 0.9 的采样点 {int((np.abs(v) > 0.9).sum())} 个")
    orig = load_audio(work / "vocals.wav", mono=True)
    f0 = extract_f0(orig)
    voiced = f0 > 0
    runs, run = [], 0
    for x in voiced:
        if x:
            run += 1
        elif run:
            runs.append(run * THOP)
            run = 0
    if run:
        runs.append(run * THOP)
    runs = np.array(runs)
    print(f"原唱连续发声段：{len(runs)} 段，其中超过 0.6 秒的 {int((runs > 0.6).sum())} 段；"
          f"而我们在这些长段里切出的字数见下：")
    t = 0.0
    seg_start = None
    for i, x in enumerate(np.append(voiced, False)):
        if x and seg_start is None:
            seg_start = i * THOP
        elif not x and seg_start is not None:
            seg_end = i * THOP
            if seg_end - seg_start > 0.6:
                inside = [s for p in phrases for s in p if seg_start - 0.05 <= s.start < seg_end]
                text = "".join(s.char for s in inside)
                print(f"    {seg_start:6.2f}–{seg_end:6.2f}s（{seg_end - seg_start:.2f}s）切成 {len(inside)} 个字：{text}")
            seg_start = None


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    bank = Voicebank("default")
    shift_test(bank)
    if len(sys.argv) > 1:
        run_report(Path(sys.argv[1]), bank)
