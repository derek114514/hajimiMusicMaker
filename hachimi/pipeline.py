"""全流程：歌曲文件 → 哈基米版成品。中间结果缓存在 work/ 下，重跑同一段很快。"""
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import frame_rms, load_audio, probe_duration, save_wav, to_mp3
from .config import HOP, OUTPUT, SR, WORK


@dataclass
class Options:
    start: float | None = None      # 片段起点（秒）；None 表示自动挑最响的一段
    duration: float = 60.0          # 片段长度（秒）；0 表示整首
    voice: str = "default"          # 声库文件夹名
    transpose: int | None = None    # 人声移调（半音）；None 表示自动按八度选
    octave_shift: int = 0           # 在自动结果上再升降几个八度（界面上的「再高 / 再低一点」）
    style: str = "mix"              # mix / hachimi / manbo
    seed: int = 0                   # 换一个数得到另一版歌词
    vocal_gain_db: float = 0.0      # 人声相对原唱的音量（0 = 和原唱一样响）
    reverb: float = 1.0             # 混响倍数：1 = 和原唱差不多，0 = 不加
    eq_strength: float = 0.75       # 音色向原唱靠拢的程度，0 关闭
    formant: float = 0.0            # 共鸣移动（半音）：负值更厚更成熟，正值更尖更稚嫩
    tag: str = ""                   # 加在输出文件名后面，用来区分不同版本
    dynamics: float = 0.5           # 跟随原唱强弱的程度，0 关闭
    language: str = "zh"            # 原曲语言，只对 GAME 有用
    backing: str = "auto"           # 伴奏处理：auto 自动判断；keep 保留；drop 丢弃（只出人声）
    sfx: bool = True                # 是否在句间空档插入 sfx/ 文件夹里的音效
    note_engine: str = "builtin"    # builtin：内置切分；game：openvpi/GAME 模型（需另行启用）
    mode: str = "auto"              # auto 自动判断；vocal 跟人声；instrumental 纯音乐（跟乐器主旋律）
    hachimi_backing: float = 0.0    # 哈基米伴奏的比例：0 = 全是原伴奏，1 = 伴奏全换成哈基米的声音


def pick_segment(path: Path, duration: float) -> float:
    """挑整首歌里平均响度最高的一段，通常就是副歌。返回起点秒数。"""
    total = probe_duration(path)
    if duration <= 0 or total <= duration + 5:
        return 0.0
    sr = 11025
    mono = load_audio(path, sr=sr, mono=True)
    env = frame_rms(mono, sr // 2, sr)           # 每 0.5 秒一个值
    win = int(duration * 2)
    if len(env) <= win:
        return 0.0
    csum = np.cumsum(np.concatenate([[0.0], env.astype(np.float64) ** 2]))
    energy = csum[win:] - csum[:-win]
    best = int(np.argmax(energy))
    # 起点往前找一个局部安静处（大概率是句间），最多挪 3 秒
    lo = max(0, best - 6)
    start = lo + int(np.argmin(env[lo:best + 1]))
    return max(0.0, start * 0.5)


def _cache_dir(path: Path, start: float, duration: float) -> Path:
    with open(path, "rb") as f:
        head = hashlib.md5(f.read(4 * 1024 * 1024)).hexdigest()
    key = f"{head}|{path.stat().st_size}|{start:.2f}|{duration:.2f}"
    return WORK / (path.stem[:24] + "_" + hashlib.md5(key.encode("utf-8")).hexdigest()[:8])


def prune_cache(keep: int = 6, protect: Path | None = None) -> int:
    """缓存自动清理：work/ 下每生成一次就多一个文件夹（分轨 wav，几十 MB），
    只保留最近用过的 keep 个，其余删掉。只动本程序自己生成的缓存文件夹
    （名字以 _8位十六进制 结尾、里面有分轨文件），别的一概不碰。返回删掉了几个。
    """
    import re
    import shutil
    if not WORK.is_dir():
        return 0
    dirs = [d for d in WORK.iterdir()
            if d.is_dir() and re.search(r"_[0-9a-f]{8}$", d.name) and (d / "vocals.wav").exists()]
    dirs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    removed = 0
    for d in dirs[keep:]:
        if protect is not None and d.resolve() == protect.resolve():
            continue
        shutil.rmtree(d, ignore_errors=True)
        removed += 1
    return removed


def _spoken_spans(phrases, dropped_notes, lyrics):
    """挑出念白段，并把紧挨着的、被丢掉的低音音符并进去，免得话说一半被掐掉。"""
    phrases, spoken = lyrics.split_spoken(phrases)
    grown = True
    while grown and spoken:
        grown = False
        for k, (a, b) in enumerate(spoken):
            for x in dropped_notes:
                if x.pitch > 70 or (x.start >= a and x.end <= b):
                    continue
                if -0.35 < x.start - b < 0.35 or -0.35 < a - x.end < 0.35:
                    na, nb = min(a, x.start), max(b, x.end)
                    if (na, nb) != (a, b):
                        spoken[k] = (na, nb)
                        a, b = na, nb
                        grown = True
    for k, (a, b) in enumerate(spoken):   # 不能盖到哈基米要唱的地方
        for p in phrases:
            if p[0].start > a:
                b = min(b, p[0].start - 0.05)
            if p[-1].end < b and p[-1].end > a:
                a = max(a, p[-1].end + 0.05)
        spoken[k] = (a, b)
    return phrases, [(a, b) for a, b in spoken if b - a > 0.2]


def make(song: Path, opt: Options | None = None, log=print) -> dict:
    from . import lyrics, mix as mixer, notes as notes_mod, pitch, separate, sfx, synth, verify
    from .voicebank import Voicebank

    opt = opt or Options()
    song = Path(song)
    t_begin = time.time()

    total = probe_duration(song)
    duration = total if opt.duration <= 0 else min(opt.duration, total)
    start = opt.start if opt.start is not None else pick_segment(song, duration)
    start = max(0.0, min(start, max(0.0, total - duration)))
    log(f"[1/6] 选段：从 {start:.1f} 秒开始，共 {duration:.1f} 秒（全曲 {total:.1f} 秒）")

    work = _cache_dir(song, start, duration)
    work.mkdir(parents=True, exist_ok=True)
    vocal_path, inst_path, melodic_path = work / "vocals.wav", work / "inst.wav", work / "melodic.wav"
    drums_path, bass_path = work / "drums.wav", work / "bass.wav"
    if all(p.exists() for p in (vocal_path, inst_path, melodic_path, drums_path, bass_path)):
        log("[2/6] 分离人声与伴奏：使用缓存")
        vocals = load_audio(vocal_path)
        inst = load_audio(inst_path)
    else:
        log("[2/6] 分离人声与伴奏…")
        mix_in = load_audio(song, start=start, duration=duration)
        stem = separate.separate(mix_in)
        vocals, inst = stem["vocals"], stem["inst"]
        for path, key in ((vocal_path, "vocals"), (inst_path, "inst"), (melodic_path, "melodic"),
                          (drums_path, "drums"), (bass_path, "bass")):
            save_wav(path, stem[key])
    n = inst.shape[1]
    vocal_mono = vocals.mean(0)
    original = inst + vocals                   # 原曲这一段

    # 三种输入：普通歌曲（人声 + 伴奏）、清唱（几乎只有人声）、纯音乐（几乎没有人声）
    inst_db = 20 * np.log10(float(np.sqrt(np.mean(inst ** 2))) + 1e-9)
    vocal_db = 20 * np.log10(float(np.sqrt(np.mean(vocals ** 2))) + 1e-9)
    if opt.mode == "auto":
        instrumental = vocal_db < inst_db - 20.0
    else:
        instrumental = opt.mode == "instrumental"
    vb = Voicebank(opt.voice)
    dropped_notes: list = []
    spoken: list = []

    if instrumental:
        from . import melody
        log(f"      人声比伴奏低 {inst_db - vocal_db:.0f} dB → 判定为纯音乐，改为跟随乐器的主旋律")
        log("[3/6] 识别乐器主旋律…")
        keep_backing = True
        backing = original                      # 纯音乐整首都是「伴奏」，原样保留
        lead_mono = load_audio(melodic_path, mono=True)[:n]
        rms = frame_rms(lead_mono, HOP, 2048)
        note_list = melody.extract_melody(melodic_path, n / SR)
        f0 = None
        engine = "乐器扒谱"
    else:
        if opt.backing == "auto":
            keep_backing = inst_db > vocal_db - 8.0
        else:
            keep_backing = opt.backing == "keep"
        log(f"      伴奏比人声{'高' if inst_db >= vocal_db else '低'} {abs(inst_db - vocal_db):.1f} dB → "
            + ("保留伴奏" if keep_backing else "判定为纯人声，丢弃剩余的背景声"))
        backing = inst if keep_backing else np.zeros_like(inst)
        log("[3/6] 提取旋律…")
        lead_mono = vocal_mono
        f0 = pitch.extract_f0(vocal_mono)
        rms = frame_rms(vocal_mono, HOP, 2048)
        engine = opt.note_engine
        if engine == "game":
            if not notes_mod.game_available():
                raise RuntimeError("没有找到 GAME 模型，请改用 --note-engine builtin")
            note_list = notes_mod.extract_notes(vocal_path, work, language=opt.language)
        else:
            onsets = notes_mod.detect_onsets(vocal_mono, SR, HOP)
            note_list = notes_mod.segment_notes(f0, rms, HOP / SR, onsets=onsets)
        note_list, dropped_notes = notes_mod.clean_notes(note_list, rms, HOP / SR)
    dropped = len(dropped_notes)
    log(f"      旋律来源：{engine}，共 {len(note_list)} 个音"
        + (f"（另有 {dropped} 个太轻或音高离谱的已丢弃）" if dropped else ""))
    (work / "notes_used.json").write_text(
        json.dumps([[round(x.start, 4), round(x.end, 4), round(x.pitch, 3), bool(x.slur)]
                    for x in note_list]),
        encoding="utf-8")
    if not note_list:
        raise RuntimeError("这一段没有找到可以跟的旋律，换一段或换一首试试")

    log("[4/6] 填词…")
    phrases = lyrics.assign_lyrics(note_list, vb.chars, seed=opt.seed, style=opt.style,
                                   capacity=vb.capacities)
    if not instrumental:
        phrases, spoken = _spoken_spans(phrases, dropped_notes, lyrics)
        if spoken:
            log("      念白段不唱、保留原声：" + "、".join(f"{a:.1f}–{b:.1f}s" for a, b in spoken))
    text = lyrics.lyrics_text(phrases)
    if opt.transpose is not None:
        transpose = opt.transpose
    elif instrumental:      # 乐器的音区和人声无关，让声线落在自己舒服的地方
        transpose = synth.auto_transpose(phrases, vb, stay=0.3, below_center=2.0)
    else:
        transpose = synth.auto_transpose(phrases, vb)
    transpose += 12 * opt.octave_shift

    log(f"[5/6] 合成人声（移调 {transpose:+d} 半音）…")
    hachimi_vocal, target_f0 = synth.synthesize(
        phrases, vb, n, orig_f0=f0, transpose=transpose,
        vocal_rms=rms, rms_hop=HOP, dynamics=opt.dynamics, seed=opt.seed, formant=opt.formant)
    save_wav(work / "hachimi_vocal.wav", hachimi_vocal)
    sfx_placed = []
    if opt.sfx:
        sfx_track, sfx_placed = sfx.place(phrases, n, hachimi_vocal)
        if sfx_placed:
            log("      插入音效：" + "、".join(f"{name}@{t}s" for t, name in sfx_placed))
            hachimi_vocal = hachimi_vocal + sfx_track

    log("[6/6] 混音…")
    backing_info: dict = {}
    share = float(np.clip(opt.hachimi_backing, 0.0, 1.0))
    if share > 0 and keep_backing:
        from . import backing as backing_mod
        log(f"      用哈基米的声音重新演奏伴奏（比例 {share:.0%}）…")
        drums, bass = load_audio(drums_path)[:, :n], load_audio(bass_path)[:, :n]
        stems = {"drums": drums, "bass": bass, "other": inst - drums - bass}
        hb, backing_info = backing_mod.build(stems, bass_path, vb, n)
        # 整体响度对齐原伴奏，这样拖动比例时只是音色在变，音量不会忽大忽小
        r_orig = float(np.sqrt(np.mean(inst ** 2)))
        r_new = float(np.sqrt(np.mean(hb ** 2)))
        if r_new > 1e-6 and r_orig > 1e-6:
            hb = hb * (r_orig / r_new)
        save_wav(work / "hachimi_backing.wav", hb)
        # 等功率交叉：比例一半时两边各自略低，合起来响度不变
        backing = backing * float(np.cos(share * np.pi / 2)) + hb * float(np.sin(share * np.pi / 2))
        backing_info["share"] = share
    if spoken:   # 念白段把原唱加回伴奏里，两头做淡入淡出
        keep = np.zeros(n, dtype=np.float32)
        ramp = int(0.04 * SR)
        for a, b in spoken:
            i, j = max(0, int((a - 0.08) * SR)), min(n, int((b + 0.2) * SR))
            if j - i > 2 * ramp:
                seg = np.ones(j - i, dtype=np.float32)
                seg[:ramp] = np.linspace(0, 1, ramp)
                seg[-ramp:] = np.linspace(1, 0, ramp)
                keep[i:j] = np.maximum(keep[i:j], seg)
        backing = backing + vocals * keep
    spans = [(p[0].start, p[-1].end) for p in phrases if p]
    final, mix_info = mixer.mix(
        hachimi_vocal, backing, original,
        lead_ref=None if instrumental else vocal_mono, lead_f0=f0, spans=spans,
        vocal_gain_db=opt.vocal_gain_db, reverb=opt.reverb, eq_strength=opt.eq_strength)
    save_wav(work / "hachimi_vocal_processed.wav", mix_info.pop("_processed_vocal"))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    suffix = ("" if opt.seed == 0 else f"_v{opt.seed}") + (f"_{opt.tag}" if opt.tag else "")
    out_wav = OUTPUT / f"{song.stem}_哈基米{suffix}.wav"
    save_wav(out_wav, final)
    out_mp3 = out_wav.with_suffix(".mp3")
    to_mp3(out_wav, out_mp3)

    n_syll = sum(len(p) for p in phrases)
    pure_vocal = load_audio(work / "hachimi_vocal.wav", mono=True)[:n]
    report = {
        "song": str(song),
        "mode": "纯音乐" if instrumental else ("人声" if keep_backing else "清唱"),
        "start": start, "duration": duration,
        "notes": len(note_list), "syllables": n_syll, "phrases": len(phrases),
        "transpose": transpose,
        "backing_kept": bool(keep_backing),
        "notes_dropped": dropped,
        "spoken_kept": [[round(a, 2), round(b, 2)] for a, b in spoken],
        "mix": mix_info,
        "hachimi_backing": backing_info,
        "sfx": sfx_placed,
        "f0_from_original": float(np.mean(f0 > 0)) if f0 is not None else 0.0,
        "pitch": verify.pitch_report(pure_vocal, target_f0, phrases),
        "loudness": verify.loudness_report(final),
        "seconds": round(time.time() - t_begin, 1),
        "output_wav": str(out_wav), "output_mp3": str(out_mp3), "work_dir": str(work),
    }
    (work / "lyrics.txt").write_text(text, encoding="utf-8")
    (work / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    verify.plot_compare(work / "compare.png", lead_mono, pure_vocal, target_f0, phrases,
                        t0=0.0, t1=min(20.0, n / SR))
    report["lyrics"] = text
    work.touch()                      # 标记为刚用过，清理时排在最后
    prune_cache(protect=work)
    log(f"完成，用时 {report['seconds']} 秒 → {out_mp3}")
    return report
