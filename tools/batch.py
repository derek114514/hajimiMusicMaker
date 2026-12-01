r"""批量测试：把 songs\ 里的歌都跑一遍，汇总关键数据，成品放在 output\批量\。

    .venv\Scripts\python tools\batch.py            # 全部
    .venv\Scripts\python tools\batch.py 男声 纯音乐  # 只跑文件名里含这些字的
"""
import json
import shutil
import sys
import traceback
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from hachimi.audio import load_audio  # noqa: E402
from hachimi.config import OUTPUT, ROOT, SR  # noqa: E402
from hachimi.mix import _active_rms, _ltas, tail_decay_db  # noqa: E402
from hachimi.pipeline import Options, make  # noqa: E402
from hachimi.pitch import extract_f0, hz_to_midi  # noqa: E402

AUDIO_EXT = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".mp4"}


def metrics(rep: dict) -> dict:
    w = Path(rep["work_dir"])
    lead = load_audio(w / "vocals.wav", mono=True)          # 主旋律那一轨（人声，或纯音乐模式下的主奏）
    inst = load_audio(w / "inst.wav", mono=True)
    pv = load_audio(w / "hachimi_vocal_processed.wav", mono=True)
    f0o, f0h = extract_f0(lead), extract_f0(pv)
    n = min(len(f0o), len(f0h))
    vo, vh = f0o[:n] > 0, f0h[:n] > 0
    mo, mh = hz_to_midi(f0o[:n]), hz_to_midi(f0h[:n])
    both = vo & vh
    out = {
        "移调": rep["transpose"],
        "字/秒": round(rep["syllables"] / rep["duration"], 1),
        "丢弃音符": rep.get("notes_dropped", 0),
        "念白段": len(rep.get("spoken_kept", [])),
    }
    if both.sum() > 20:
        d = mh[both] - mo[both]
        k = 12 * round(float(np.median(d)) / 12)
        out["旋律吻合"] = f"{np.mean(np.abs(d - k) < 0.5):.0%}"
        out["原唱有声而没唱"] = f"{np.mean(vo & ~vh) / max(vo.mean(), 1e-9):.0%}"
        out["音高中位 原/合"] = f"{np.median(mo[vo]):.0f}/{np.median(mh[vh]):.0f}"
    fr = np.fft.rfftfreq(4096, 1 / SR)
    so, sh = _ltas(lead), _ltas(pv)
    if so.sum() > 0 and sh.sum() > 0:
        for lo, hi, name in [(80, 250, "低频差dB"), (2000, 5000, "刺耳区差dB")]:
            m = (fr >= lo) & (fr < hi)
            out[name] = round(float(10 * np.log10((sh[m].sum() / sh.sum()) / (so[m].sum() / so.sum() + 1e-12) + 1e-12)), 1)
    db = lambda x: 20 * np.log10(x + 1e-9)  # noqa: E731
    out["主旋律轨比伴奏dB"] = round(float(db(_active_rms(lead)) - db(np.sqrt(np.mean(inst ** 2)))), 1)
    mix = rep.get("mix", {})
    out["尾音 原/合"] = f"{mix.get('orig_tail_decay_db')}/{mix.get('our_tail_decay_db')}"
    out["响度LUFS"] = round(rep["loudness"]["lufs"], 1)
    out["用时秒"] = rep["seconds"]
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    keys = sys.argv[1:]
    songs = [p for p in sorted((ROOT / "songs").iterdir())
             if p.suffix.lower() in AUDIO_EXT and (not keys or any(k in p.name for k in keys))]
    dest = OUTPUT / "批量"
    dest.mkdir(parents=True, exist_ok=True)
    rows = {}
    for song in songs:
        try:
            rep = make(song, Options(duration=45.0), log=lambda m: None)
            shutil.move(rep["output_mp3"], dest / f"{song.stem}.mp3")
            Path(rep["output_wav"]).unlink(missing_ok=True)
            row = {"选段": f"{rep['start']:.0f}s起", "模式": rep.get("mode", "人声")}
            row.update(metrics(rep))
            rows[song.stem] = row
            (dest / f"{song.stem}_歌词.txt").write_text(rep["lyrics"], encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            rows[song.stem] = {"失败": f"{type(e).__name__}: {e}"}
            traceback.print_exc(limit=2)
    names = list(rows)
    cols = []
    for r in rows.values():
        for k in r:
            if k not in cols:
                cols.append(k)
    print("\n" + "指标".ljust(12) + "".join(n[:10].rjust(14) for n in names))
    for c in cols:
        print(c.ljust(12) + "".join(str(rows[n].get(c, "-"))[:13].rjust(14) for n in names))
    (dest / "汇总.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
