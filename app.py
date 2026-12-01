"""哈基米工坊：本地网页界面。双击「启动哈基米.bat」即可，不需要敲命令。

所有处理都在本机完成，歌曲不会上传到任何地方。
"""
import argparse
import os
import re
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402

from hachimi.config import OUTPUT  # noqa: E402
from hachimi.pipeline import Options, make  # noqa: E402
from hachimi.sfx import SFX_DIR, load_sfx  # noqa: E402

SEG_AUTO, SEG_FULL, SEG_MANUAL = "自动挑最带劲的一段", "整首都做", "我自己指定"
STYLES = {"混合（推荐）": "mix", "纯哈基米": "hachimi", "多来点曼波": "manbo"}
OCTAVES = {"自动": 0, "再高一个八度": 1, "再低一个八度": -1}
BACKINGS = {"自动判断": "auto", "保留伴奏": "keep", "只要人声": "drop"}


def generate(song, backing_share, seg_mode, start, duration, style, octave, vocal_gain, reverb,
             backing, use_sfx, seed, progress=gr.Progress()):
    if not song:
        raise gr.Error("请先把歌拖进左边的框里")
    path = Path(song)

    def log(msg: str) -> None:
        m = re.match(r"\[(\d)/(\d)\]\s*(.*)", msg)
        if m:
            progress(int(m.group(1)) / (int(m.group(2)) + 1), desc=m.group(3))

    opt = Options(
        start=None if seg_mode == SEG_AUTO else (0.0 if seg_mode == SEG_FULL else float(start or 0)),
        duration=0.0 if seg_mode == SEG_FULL else float(duration),
        style=STYLES[style],
        octave_shift=OCTAVES[octave],
        vocal_gain_db=float(vocal_gain),
        reverb=float(reverb),
        backing=BACKINGS[backing],
        sfx=bool(use_sfx),
        hachimi_backing=float(backing_share),
        seed=int(seed),
    )
    progress(0.02, desc="准备中（第一次要加载模型，稍等）")
    try:
        report = make(path, opt, log=log)
    except Exception as e:  # noqa: BLE001 —— 界面上要给出人话，而不是一屏报错
        raise gr.Error(f"没做成：{e}") from e

    m, s = divmod(int(report["start"]), 60)
    lines = [
        f"**做好了**，用时 {report['seconds']} 秒。",
        f"- 选的是原曲 {m}:{s:02d} 开始的 {report['duration']:.0f} 秒",
        f"- 一共 {report['syllables']} 个字、{report['phrases']} 句",
        {"纯音乐": "- 这首没有人声，哈基米跟的是乐器的主旋律",
         "人声": "- 保留了原曲伴奏",
         "清唱": "- 原曲基本是纯人声，没有保留背景声"}[report["mode"]],
    ]
    hb = report.get("hachimi_backing") or {}
    if hb:
        hits = hb.get("drum_hits") or {}
        lines.append(f"- 哈基米伴奏占 {hb['share']:.0%}：鼓 {sum(hits.values())} 下、"
                     f"贝斯 {hb.get('bass_notes', 0)} 个音、和弦 {hb.get('chords', 0)} 个")
    if report.get("spoken_kept"):
        lines.append("- 有 " + str(len(report["spoken_kept"])) + " 段念白没有让哈基米唱，保留了原声")
    if report["sfx"]:
        lines.append("- 插入了音效：" + "、".join(name for _, name in report["sfx"]))
    lines.append(f"- 文件保存在：`{report['output_mp3']}`")
    return report["output_mp3"], "\n".join(lines), report["lyrics"]


def build() -> gr.Blocks:
    sfx_names = [name for name, _ in load_sfx()]
    sfx_hint = ("已找到音效：" + "、".join(sfx_names)) if sfx_names else \
        f"音效文件夹是空的。把 wow 之类的音效（音频或视频都行）放进 {SFX_DIR} 就会自动用上"

    with gr.Blocks(title="哈基米工坊", analytics_enabled=False) as demo:
        gr.Markdown("# 哈基米工坊\n把一首歌拖进来，点一下按钮，变成哈基米音乐。全程在你自己的电脑上处理。")
        seed = gr.State(0)
        with gr.Row():
            with gr.Column(scale=1):
                song = gr.File(label="① 把歌拖到这里（mp3 / wav / flac / m4a / mp4 都行）",
                               file_types=["audio", "video"], type="filepath", height=150)
                backing_share = gr.Slider(
                    0, 1, value=0, step=0.1, label="伴奏里哈基米的比例",
                    info="0 = 原来的伴奏不动；0.5 = 原伴奏和哈基米伴奏各一半；1 = 鼓、贝斯、和弦全换成哈基米的声音")
                go = gr.Button("② 生成哈基米", variant="primary", size="lg")
                with gr.Accordion("高级选项（看不懂可以不动）", open=False):
                    seg_mode = gr.Radio([SEG_AUTO, SEG_FULL, SEG_MANUAL], value=SEG_AUTO, label="做哪一段")
                    with gr.Row():
                        start = gr.Number(label="从第几秒开始（只在「我自己指定」时有用）", value=0, minimum=0)
                        duration = gr.Slider(15, 180, value=60, step=5, label="做多长（秒）")
                    style = gr.Radio(list(STYLES), value="混合（推荐）", label="歌词风格")
                    octave = gr.Radio(list(OCTAVES), value="自动", label="人声音高")
                    vocal_gain = gr.Slider(-6, 6, value=0, step=0.5, label="人声音量（0 = 和原唱一样响）")
                    reverb = gr.Slider(0, 2, value=1, step=0.1, label="混响（1 = 和原唱差不多，0 = 不加）")
                    backing = gr.Radio(list(BACKINGS), value="自动判断", label="伴奏")
                    use_sfx = gr.Checkbox(value=True, label="在句子之间插入音效", info=sfx_hint)
            with gr.Column(scale=1):
                audio = gr.Audio(label="③ 试听（右上角可以下载）", type="filepath", interactive=False)
                status = gr.Markdown("做好之后会显示在这里。")
                lyrics = gr.Textbox(label="这一版的歌词", lines=8, interactive=False)
                again = gr.Button("不满意？换一版歌词再来一次")

        inputs = [song, backing_share, seg_mode, start, duration, style, octave, vocal_gain, reverb,
                  backing, use_sfx, seed]
        outputs = [audio, status, lyrics]
        go.click(lambda: 0, None, seed).then(generate, inputs, outputs)
        again.click(lambda s: s + 1, seed, seed).then(generate, inputs, outputs)
    return demo


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=None, help="端口，不填则自动找一个空闲的")
    ap.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    a = ap.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    SFX_DIR.mkdir(parents=True, exist_ok=True)
    build().queue(max_size=4).launch(
        server_name="127.0.0.1", server_port=a.port, inbrowser=not a.no_browser,
        show_error=True, theme=gr.themes.Soft(), allowed_paths=[str(OUTPUT)],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
