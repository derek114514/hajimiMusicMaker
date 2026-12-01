r"""检查哈基米伴奏和原伴奏对不对得上：和声（音级分布相似度）、鼓点落点、响度。

    .venv\Scripts\python tools\check_backing.py work\某次生成的文件夹
"""
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from hachimi.audio import load_audio  # noqa: E402
from hachimi.config import SR  # noqa: E402


def main() -> int:
    import librosa
    sys.stdout.reconfigure(encoding="utf-8")
    w = Path(sys.argv[1])
    rep = json.loads((w / "report.json").read_text(encoding="utf-8"))
    print("统计：", json.dumps(rep.get("hachimi_backing"), ensure_ascii=False))
    hb = load_audio(w / "hachimi_backing.wav", mono=True)
    inst = load_audio(w / "inst.wav", mono=True)
    drums = load_audio(w / "drums.wav", mono=True)
    bass = load_audio(w / "bass.wav", mono=True)
    n = min(len(hb), len(inst))
    hb, inst, drums, bass = hb[:n], inst[:n], drums[:n], bass[:n]
    other = inst - drums - bass
    db = lambda x: 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)  # noqa: E731
    print(f"响度：原伴奏 {db(inst):.1f} dB | 哈基米伴奏 {db(hb):.1f} dB "
          f"（原曲分轨：鼓 {db(drums):.1f}，贝斯 {db(bass):.1f}，其他乐器 {db(other):.1f}）")

    # 和声：每 0.5 秒比较一次音级分布，1 = 完全一致，随机大约 0.5
    hop = 2048
    ca = librosa.feature.chroma_cqt(y=other + bass, sr=SR, hop_length=hop)
    cb = librosa.feature.chroma_cqt(y=hb, sr=SR, hop_length=hop)
    k = min(ca.shape[1], cb.shape[1])
    step = int(0.5 * SR / hop)
    sims, shifted = [], []
    for i in range(0, k - step, step):
        a, b = ca[:, i:i + step].mean(1), cb[:, i:i + step].mean(1)
        if np.linalg.norm(a) < 1e-6 or np.linalg.norm(b) < 1e-6:
            continue
        sims.append(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
        shifted.append(float(a @ np.roll(b, 1) / np.linalg.norm(a) / np.linalg.norm(b)))   # 错开半音当对照
    print(f"和声吻合度：{np.mean(sims):.2f}（对照：整体错开一个半音时为 {np.mean(shifted):.2f}；差距越大说明和声越对）")
    print(f"   吻合度低于 0.6 的时间占 {np.mean(np.array(sims) < 0.6):.0%}")

    # 鼓点：两边各自检测敲击点，看落点能不能对上（±40 毫秒）
    if db(drums) > -50:
        def onsets(x):
            env = librosa.onset.onset_strength(y=x, sr=SR, hop_length=256)
            return librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=256, delta=0.2,
                                              wait=int(0.06 * SR / 256), units="time")
        # 哈基米伴奏里只取鼓的频段不现实，这里用整条伴奏的敲击点，所以只看「原鼓点有没有被覆盖」
        oa, ob = onsets(drums), onsets(hb)
        hit = sum(1 for t in oa if len(ob) and np.min(np.abs(ob - t)) < 0.04)
        print(f"鼓点：原曲 {len(oa)} 下，其中 {hit} 下（{hit / max(len(oa), 1):.0%}）在哈基米伴奏里 40 毫秒内有对应的敲击")

    # 「像不像男人呻吟」的两个硬指标：有没有声音落在男声说话的音区、有没有拖长音
    from hachimi.pitch import extract_f0
    f0 = extract_f0(hb, f0_min=50, f0_max=1000)
    v = f0[f0 > 0]
    runs, run = [], 0
    for x in f0 > 0:
        if x:
            run += 1
        elif run:
            runs.append(run * 512 / SR)
            run = 0
    if run:
        runs.append(run * 512 / SR)
    runs = np.array(runs) if runs else np.zeros(1)
    if len(v):
        print(f"人声检查：有音高的声音占 {np.mean(f0 > 0):.0%} 的时间，中位 {np.median(v):.0f} Hz；"
              f"落在男声说话音区（85–180 Hz）的占 {np.mean((v > 85) & (v < 180)):.0%}；"
              f"一口气最长 {runs.max():.2f} 秒，超过 1 秒的 {int((runs > 1).sum())} 段")
    else:
        print("人声检查：哈基米伴奏里没有检测到有音高的声音")
    return 0


if __name__ == "__main__":
    sys.exit(main())
