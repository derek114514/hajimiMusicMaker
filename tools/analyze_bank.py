"""量一量声库里长采样的自然特征：音高起伏、颤音、频谱逐帧波动。用来给合成参数定标。"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from hachimi.audio import load_audio  # noqa: E402
from hachimi.config import HOP, SR, THOP, VOICEBANK, WORK  # noqa: E402
from hachimi.pitch import extract_f0, hz_to_midi  # noqa: E402
from hachimi.vocoder import wav_to_mel  # noqa: E402


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False

    names = sys.argv[1:] or ["豆", "绿", "路", "库", "米7", "米3", "噶", "北"]
    fig, axes = plt.subplots(len(names), 2, figsize=(15, 2.6 * len(names)), squeeze=False)
    for row, name in enumerate(names):
        wav = load_audio(VOICEBANK / "default" / f"{name}.wav", mono=True)
        pad = np.zeros(SR // 4, np.float32)
        f0 = extract_f0(np.concatenate([pad, wav, pad]), hop=128)
        k = SR // 4 // 128
        f0 = f0[k:k + len(wav) // 128 + 1]
        midi = hz_to_midi(f0)
        v = f0 > 0
        t = np.arange(len(f0)) * 128 / SR
        mel = wav_to_mel(wav)                       # 帧移 512，和合成时一致
        d = np.abs(np.diff(mel, axis=0))
        mid = slice(len(d) // 4, max(len(d) // 4 + 1, 3 * len(d) // 4))
        flux_lo = float(d[mid, :40].mean()) if len(d) > 4 else float("nan")
        flux_hi = float(d[mid, 70:].mean()) if len(d) > 4 else float("nan")
        if v.sum() > 8:
            mv = midi[v]
            core = mv[len(mv) // 5: len(mv) - len(mv) // 10]
            trend = np.polyval(np.polyfit(np.arange(len(core)), core, 1), np.arange(len(core)))
            resid = (core - trend) * 100
            print(f"{name}: 时长 {len(wav) / SR:.2f}s 有声比例 {v.mean():.2f} "
                  f"音高范围 {np.ptp(core) * 100:.0f} 音分 去趋势起伏 std {resid.std():.1f} 音分 "
                  f"首尾差 {(core[-1] - core[0]) * 100:+.0f} 音分 | 频谱逐帧波动 低频 {flux_lo:.3f} 高频 {flux_hi:.3f}")
        else:
            print(f"{name}: 有声帧太少")
        axes[row, 0].plot(t[v], midi[v], ".", ms=2)
        axes[row, 0].set_title(f"{name} 音高（MIDI）")
        axes[row, 1].imshow(mel.T, origin="lower", aspect="auto", cmap="magma", vmin=-9, vmax=1,
                            extent=[0, mel.shape[0] * THOP, 0, 128])
        axes[row, 1].set_title(f"{name} 频谱")
    fig.tight_layout()
    out = WORK / "bank_analysis.png"
    fig.savefig(out, dpi=70)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
