r"""录下电脑正在播放的声音（系统声音回环），存成 wav。
用来从网页视频里录音效：先开始录，再去播放视频。

    .venv\Scripts\python tools\record_system.py 输出.wav 秒数
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import soundcard as sc  # noqa: E402

from hachimi.audio import save_wav  # noqa: E402
from hachimi.config import SR  # noqa: E402


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    out, seconds = Path(sys.argv[1]), float(sys.argv[2])
    speaker = sc.default_speaker()
    loop = sc.get_microphone(id=str(speaker.name), include_loopback=True)
    print(f"开始录制「{speaker.name}」的输出，共 {seconds:.0f} 秒…", flush=True)
    with loop.recorder(samplerate=SR, channels=2) as rec:
        data = rec.record(numframes=int(seconds * SR))
    audio = np.asarray(data, dtype=np.float32).T
    save_wav(out, audio)
    peak = float(np.abs(audio).max())
    print(f"录完了：{out}，峰值 {peak:.3f}" + ("（几乎没有声音！）" if peak < 0.003 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
