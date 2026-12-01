"""命令行入口。

    .venv\\Scripts\\python make.py 歌曲.mp3
    .venv\\Scripts\\python make.py 歌曲.mp3 --start 62 --duration 45
    .venv\\Scripts\\python make.py 歌曲.mp3 --seed 2        # 换一版歌词
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from hachimi.pipeline import Options, make  # noqa: E402


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="把一首歌变成哈基米音乐")
    ap.add_argument("song", type=Path, help="歌曲文件（mp3 / wav / flac / m4a / 视频都行）")
    ap.add_argument("--start", type=float, default=None, help="片段起点秒数，不填则自动挑最响的一段")
    ap.add_argument("--duration", type=float, default=60.0, help="片段长度秒数，0 表示整首（默认 60）")
    ap.add_argument("--voice", default="default", help="声库文件夹名（voicebank/ 下）")
    ap.add_argument("--transpose", type=int, default=None, help="人声移调半音数，不填则自动")
    ap.add_argument("--style", choices=["mix", "hachimi", "manbo"], default="mix")
    ap.add_argument("--seed", type=int, default=0, help="换个数字得到另一版歌词")
    ap.add_argument("--vocal-gain", type=float, default=0.0, help="人声音量（dB，相对原唱）")
    ap.add_argument("--reverb", type=float, default=1.0, help="混响倍数：1 和原唱差不多，0 不加")
    ap.add_argument("--eq", type=float, default=0.75, help="音色向原唱靠拢的程度，0 关闭")
    ap.add_argument("--dynamics", type=float, default=0.5)
    ap.add_argument("--language", default="zh", choices=["zh", "en", "ja", "yue"])
    ap.add_argument("--note-engine", choices=["builtin", "game"], default="builtin",
                    help="音符切分方式：builtin 内置规则；game 用 openvpi/GAME 模型")
    ap.add_argument("--backing", choices=["auto", "keep", "drop"], default="auto",
                    help="伴奏处理：auto 自动判断是不是纯人声；keep 保留；drop 丢弃")
    ap.add_argument("--mode", choices=["auto", "vocal", "instrumental"], default="auto",
                    help="auto 自动判断；vocal 跟人声；instrumental 纯音乐，跟乐器主旋律")
    ap.add_argument("--hachimi-backing", type=float, default=0.0,
                    help="哈基米伴奏的比例：0 全是原伴奏，1 伴奏全换成哈基米的声音")
    ap.add_argument("--no-sfx", action="store_true", help="不插入 sfx/ 文件夹里的音效")
    a = ap.parse_args()
    if not a.song.exists():
        print(f"找不到文件：{a.song}")
        return 1
    report = make(a.song, Options(
        start=a.start, duration=a.duration, voice=a.voice, transpose=a.transpose,
        style=a.style, seed=a.seed, vocal_gain_db=a.vocal_gain, reverb=a.reverb,
        dynamics=a.dynamics, language=a.language, note_engine=a.note_engine, sfx=not a.no_sfx, backing=a.backing,
        eq_strength=a.eq, mode=a.mode, hachimi_backing=a.hachimi_backing))
    lyrics = report.pop("lyrics")
    print("\n歌词：\n" + lyrics)
    print("\n核对数据：\n" + json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
