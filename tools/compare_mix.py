r"""对比某次生成里「原唱」和「处理后的合成人声」：音高、频段、响度、尾音。

    .venv\Scripts\python tools\compare_mix.py work\某次生成的文件夹
"""
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from hachimi.audio import frame_rms, load_audio  # noqa: E402
from hachimi.config import SR  # noqa: E402
from hachimi.mix import _active_rms, _ltas, tail_decay_db  # noqa: E402
from hachimi.pitch import extract_f0, hz_to_midi  # noqa: E402

BANDS = [(80, 250, "低频(厚度)"), (250, 800, "中低(温暖)"), (800, 2000, "中频"),
         (2000, 5000, "中高(刺耳区)"), (5000, 9000, "齿音区"), (9000, 16000, "空气感")]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    w = Path(sys.argv[1])
    rep = json.loads((w / "report.json").read_text(encoding="utf-8"))
    voc = load_audio(w / "vocals.wav", mono=True)
    inst = load_audio(w / "inst.wav", mono=True)
    pv = load_audio(w / "hachimi_vocal_processed.wav", mono=True)
    out = load_audio(rep["output_wav"], mono=True)
    db = lambda x: 20 * np.log10(x + 1e-9)  # noqa: E731
    print(f"移调 {rep['transpose']:+d}；混音记录 {rep.get('mix')}")
    print(f"响度(有声部分)：原唱 {db(_active_rms(voc)):.1f} | 处理后合成人声 {db(_active_rms(pv)):.1f} | "
          f"伴奏 {db(np.sqrt(np.mean(inst ** 2))):.1f}")
    f0o, f0h = extract_f0(voc), extract_f0(pv)
    n = min(len(f0o), len(f0h))
    vo, vh = f0o[:n] > 0, f0h[:n] > 0
    mo, mh = hz_to_midi(f0o[:n]), hz_to_midi(f0h[:n])
    print(f"音高中位：原唱 {np.median(mo[vo]):.1f} | 合成 {np.median(mh[vh]):.1f}（最高 {mh[vh].max():.1f}）")
    both = vo & vh
    d = mh[both] - mo[both]
    k = 12 * round(float(np.median(d)) / 12)
    print(f"同时有声时与原唱音高一致（50 音分内，按 {k:+d} 半音对齐）的比例：{np.mean(np.abs(d - k) < 0.5):.1%}；"
          f"原唱在唱而合成没声 {np.mean(vo & ~vh) / vo.mean():.1%}")
    nfft = 4096
    fr = np.fft.rfftfreq(nfft, 1 / SR)
    so, sh = _ltas(voc), _ltas(pv)
    print("频段能量占比         原唱     合成    差(dB)")
    for lo, hi, name in BANDS:
        m = (fr >= lo) & (fr < hi)
        a, b = so[m].sum() / so.sum(), sh[m].sum() / sh.sum()
        print(f"  {name:10s} {lo:>5}-{hi:<5} {a:6.1%}  {b:6.1%}  {10 * np.log10(b / a):+5.1f}")
    # 成品里的人声（成品减伴奏）句尾衰减
    scale = np.dot(out, inst) / max(np.dot(inst, inst), 1e-9)
    wet_vocal = out - scale * inst
    print(f"句尾 120ms 后衰减：原唱 {tail_decay_db(voc, f0o):.1f} dB | 成品里的合成人声 {tail_decay_db(wet_vocal, f0h):.1f} dB")
    print(f"字数 {rep['syllables']}，平均每秒 {rep['syllables'] / rep['duration']:.1f} 个；成品响度 {rep['loudness']['lufs']:.1f} LUFS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
