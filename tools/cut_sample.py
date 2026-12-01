"""从一段干净的人声里切一个单字采样，存进声库。

    .venv\\Scripts\\python tools\\cut_sample.py 来源音频 起点秒 终点秒 字名 [声库名]
    例：.venv\\Scripts\\python tools\\cut_sample.py work\\ref\\vocals.wav 10.35 11.12 路2

字名 = 汉字 + 可选编号（同一个字可以有多个采样，工具会自动挑最干净、最长的）。
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from hachimi.audio import load_audio, save_wav  # noqa: E402
from hachimi.config import SR, VOICEBANK  # noqa: E402


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 5:
        print(__doc__)
        return 1
    src, t0, t1, name = Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    bank = sys.argv[5] if len(sys.argv) > 5 else "default"
    wav = load_audio(src, mono=True)
    seg = wav[int(t0 * SR): int(t1 * SR)].copy()
    k = int(0.004 * SR)
    ramp = np.linspace(0, 1, k, dtype=np.float32)
    seg[:k] *= ramp
    seg[-k:] *= ramp[::-1]
    peak = np.abs(seg).max()
    if peak > 0:
        seg *= 0.7 / peak
    out = VOICEBANK / bank / f"{name}.wav"
    save_wav(out, seg)
    print(f"已保存 {out}（{len(seg) / SR:.2f} 秒）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
