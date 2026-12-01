# 哈基米工坊（hajimiMusicMaker）

丢一首歌进去，点一下按钮，自动按原曲旋律做成哈基米音乐。全程在自己电脑上处理，不需要会编曲、不需要扒谱。

- **有人声的歌**：自动分离人声和伴奏，按原唱旋律用「哈基米 / 南北绿豆 / 阿西噶 / 曼波」唱一遍，再混回原伴奏。
- **清唱**：直接按人声旋律重唱。
- **纯音乐**：自动扒出主旋律来唱。
- **伴奏也能哈基米化**：滑块调比例，0 是原伴奏，1 是鼓、贝斯、和弦全部换成哈基米的声音（底鼓「波」、军鼓「哈」、镲「西」、贝斯「曼波」、和弦三声部齐唱「哈·基·米」）。
- 句子间自动插入待兼诗歌剧的「wow」音效（可关）。
- 输出 wav + mp3，附带这一版的歌词；不满意可以一键换一版歌词。

## 安装（Windows）

1. 点页面上方绿色的 **Code → Download ZIP**，解压到任意文件夹（例如 `D:\哈基米`）。
2. 双击 **`安装环境.bat`**。需要联网，大约下载 3GB（主要是 PyTorch），第一次要等十几分钟。它会自动装好 uv、ffmpeg 和 Python 3.12 环境，不会影响电脑上已有的 Python。
3. 装完后双击 **`启动哈基米.bat`**，浏览器会自动打开界面。

**配置建议**：有 NVIDIA 显卡最好（作者用 RTX 5060 Laptop 8GB，一首 4 分多钟的歌整首约 45 秒做完）。没有显卡也能跑，只是慢很多。

## 使用

1. 把歌拖进网页（mp3 / wav / flac / m4a / mp4 都行）。
2. 想让伴奏也变成哈基米，就把「伴奏里哈基米的比例」往右拉。
3. 点生成，等它做完直接试听、下载。

高级选项里可以选做哪一段（自动挑最精彩的 60 秒 / 整首 / 自己指定）、歌词风格、人声音高、音量、混响、是否插入音效。默认值已经调过，一般不用动。

### 命令行

```
.venv\Scripts\python.exe make.py 歌曲.mp3 --duration 0 --hachimi-backing 0.5
```

`--duration 0` 表示整首，其余参数见 `make.py --help`。

## 原理简述

Demucs 分离人声/伴奏 → FCPE 提取音高 → 按音高跳变和咬字起点切成音符（纯音乐用 basic-pitch 扒谱）→ 规则填词 → 用哈基米采样的梅尔频谱 + 目标音高，经 PC-NSF-HiFiGAN 声码器合成 → 按原唱做音色均衡、实测校准混响、逐句跟随响度 → 混音输出。

可选的 openvpi/GAME 音符提取模型（`--note-engine game`）没有随仓库附带，也没有经过测试；默认的内置切分不需要它。

## 目录

| 路径 | 内容 |
|---|---|
| `app.py` / `启动哈基米.bat` | 网页界面 |
| `make.py` | 命令行入口 |
| `hachimi/` | 主体代码 |
| `tools/` | 自测、批量测试、对比、录系统声音等辅助脚本 |
| `voicebank/default/` | 哈基米声库采样 |
| `sfx/wow.wav` | wow 音效 |
| `models/vocoder/` | PC-NSF-HiFiGAN 声码器权重 |

`tools/batch.py` 会把 `songs/` 里的歌全跑一遍。作者测试用的是维基共享资源上的几首自由授权歌曲：Josh Woodward - Swansong（CC BY 3.0 US）、Brad Sucks - Fixing My Brain（CC BY-SA 3.0）、Syntharia - Am I Just A Mimic（CC BY 3.0）、Rimsky-Korsakov - Flight of the Bumblebee（公共领域）、Kevin MacLeod 编配的 Gymnopédie No. 1 与 Canon in D（CC BY 3.0）。歌曲本身没有放进仓库。

## 许可与致谢

本仓库内容来自不同来源，许可各不相同：

| 内容 | 来源 | 许可 |
|---|---|---|
| 本项目代码 | 本仓库 | [MIT](LICENSE) |
| `hachimi/vocoder.py` 的网络结构 | 改写自 [openhachimi/hachimisampler](https://github.com/openhachimi/hachimisampler)（上游 openvpi/SingingVocoders） | [Apache-2.0](licenses/hachimisampler-Apache-2.0.txt) |
| `models/vocoder/` 声码器权重 | [DiffSinger 社区声码器企划](https://openvpi.github.io/vocoders/)，OpenVPI Team | **CC BY-NC-SA 4.0（禁止商用）**，详见该目录下的 NOTICE |
| `voicebank/default/` 大部分采样 | [connoryyan/hachimi-automaton](https://github.com/connoryyan/hachimi-automaton) | MIT |
| `voicebank/default/` 中的 `绿2` `绿3` `路2` `路3`、`sfx/wow.wav` | 截取自 B 站流传的哈基米 / 诗歌剧素材（wow 出自 BV1Lu8XekEpK） | 版权归原作者 |

运行时还用到：[Demucs](https://github.com/facebookresearch/demucs)（MIT）、[torchfcpe](https://github.com/CNChTu/FCPE)（MIT）、[basic-pitch](https://github.com/spotify/basic-pitch)（Apache-2.0）、[Gradio](https://github.com/gradio-app/gradio)（Apache-2.0）等，由安装脚本从官方源下载。

**由于声码器权重禁止商用，用本工具生成的作品请勿用于商业用途。** 哈基米采样与音效来自网络二创素材，仅供娱乐与学习交流；如有权利人认为不妥，请提 Issue，会尽快删除。

用本工具改编他人歌曲时，请遵守原曲的版权要求。
