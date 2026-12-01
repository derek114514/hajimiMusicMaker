r"""同一段歌做几个不同处理的版本，放在 output\对比\ 里，方便直接听着挑。

    .venv\Scripts\python tools\variants.py 歌曲 起点秒 时长秒
"""
import shutil
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hachimi.config import OUTPUT  # noqa: E402
from hachimi.pipeline import Options, make  # noqa: E402

VARIANTS = [
    ("1_原伴奏", dict(hachimi_backing=0.0)),
    ("2_一半哈基米伴奏", dict(hachimi_backing=0.5)),
    ("3_全哈基米伴奏", dict(hachimi_backing=1.0)),
]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    song, start, dur = Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
    dest = OUTPUT / "对比" / song.stem
    dest.mkdir(parents=True, exist_ok=True)
    for name, kw in VARIANTS:
        rep = make(song, Options(start=start, duration=dur, tag=name, **kw), log=lambda m: None)
        out = dest / f"{name}.mp3"
        shutil.move(rep["output_mp3"], out)
        Path(rep["output_wav"]).unlink(missing_ok=True)
        print(f"{name}: 移调 {rep['transpose']:+d}，混音 {rep['mix']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
