"""填词：把音符切成乐句，再给每个音节分配一个哈基米词库里的字。

规则的出发点：
- 词尽量完整出现（哈基米、南北绿豆、曼波……），不要拆得稀碎；
- 词尾落在长音上，长音不要夹在词中间；
- 乐句开头优先用「哈基米」；
- 相同节奏的乐句得到相同的词，听起来像有「歌词」而不是乱码。
"""
import random
from dataclasses import dataclass, field

import numpy as np

from .notes import Note

# 词库：按常见程度给基础代价，越小越爱用
UNITS: list[tuple[str, float]] = [
    ("哈基米", 0.8),
    ("南北绿豆", 0.9),
    ("哈基米摸南北绿豆", 1.2),
    ("阿西噶", 1.0),
    ("哈呀库那路", 1.1),
    ("阿西噶哈呀库那路", 1.5),
    ("曼波", 0.9),
    ("哈基米曼波", 1.2),
    ("哈基", 1.6),
    ("哈", 2.2),
    ("米", 2.4),
    ("曼", 2.6),
    ("阿", 2.6),
]
STYLE_BIAS = {
    "mix": {},
    "hachimi": {"曼波": 1.0, "哈基米曼波": 0.6, "曼": 1.0},
    "manbo": {"曼波": -0.5, "哈基米曼波": -0.4, "南北绿豆": 0.4, "阿西噶哈呀库那路": 0.6},
}

SLUR_MAX_DUR = 0.13      # 短于这个且紧跟前一个音的，当作同一个字的转音
PHRASE_GAP = 0.30        # 间隔超过这个就算换句
MAX_PHRASE_SYLLABLES = 16


@dataclass
class Syllable:
    start: float
    end: float
    notes: list[Note] = field(default_factory=list)
    char: str = ""
    phrase: int = 0

    @property
    def dur(self) -> float:
        return self.end - self.start


def to_syllables(notes: list[Note]) -> list[Syllable]:
    """去掉碎音，把转音并进前一个字。"""
    out: list[Syllable] = []
    for n in notes:
        if n.dur < 0.04:
            continue
        contiguous = bool(out) and n.start - out[-1].end < 0.03
        if contiguous and (n.slur or n.dur < SLUR_MAX_DUR):
            out[-1].notes.append(n)
            out[-1].end = n.end
            continue
        if out and n.start < out[-1].end:  # 重叠时截断前一个
            out[-1].end = n.start
            out[-1].notes[-1] = Note(out[-1].notes[-1].start, n.start, out[-1].notes[-1].pitch)
        out.append(Syllable(n.start, n.end, [n]))
    return [s for s in out if s.dur >= 0.04]


def split_phrases(sylls: list[Syllable]) -> list[list[Syllable]]:
    phrases: list[list[Syllable]] = []
    cur: list[Syllable] = []
    for s in sylls:
        if cur and s.start - cur[-1].end > PHRASE_GAP:
            phrases.append(cur)
            cur = []
        cur.append(s)
    if cur:
        phrases.append(cur)

    # 太长的句子在最长的音后面切开
    result: list[list[Syllable]] = []
    stack = phrases[::-1]
    while stack:
        p = stack.pop()
        if len(p) <= MAX_PHRASE_SYLLABLES:
            result.append(p)
            continue
        lo, hi = 3, len(p) - 3
        cut = max(range(lo, hi), key=lambda i: p[i - 1].dur + (p[i].start - p[i - 1].end) * 4)
        stack.append(p[cut:])
        stack.append(p[:cut])
    for i, p in enumerate(result):
        for s in p:
            s.phrase = i
    return result


def _assign_phrase(phrase: list[Syllable], units: list[tuple[str, float]],
                   rng: random.Random | None, capacity: dict[str, float] | None = None) -> str:
    n = len(phrase)
    durs = np.array([s.dur for s in phrase])
    med = float(np.median(durs))
    gap_after = np.array([
        (phrase[i + 1].start - phrase[i].end) if i + 1 < n else 1.0 for i in range(n)
    ])
    is_long = (durs >= 1.4 * med) | (gap_after > 0.12)
    very_long = durs >= 1.8 * med

    INF = 1e9
    # best[i][u] = 前 i 个音节已填完、最后一个词是 u 的最小代价
    best = [[INF] * (len(units) + 1) for _ in range(n + 1)]
    back: list[list[tuple[int, int] | None]] = [[None] * (len(units) + 1) for _ in range(n + 1)]
    best[0][len(units)] = 0.0
    for i in range(n):
        for prev in range(len(units) + 1):
            base = best[i][prev]
            if base >= INF:
                continue
            for ui, (word, cost) in enumerate(units):
                L = len(word)
                if i + L > n:
                    continue
                c = cost
                if is_long[i + L - 1]:
                    c -= 1.0
                elif L > 1:
                    c += 0.4          # 词尾落在短音上，略扣分
                c += 1.2 * int(very_long[i:i + L - 1].sum())
                if capacity:   # 短促的字（哈、基、阿……）放在长音上会被迫拉长，要扣分
                    for j, ch in enumerate(word):
                        over = durs[i + j] / capacity.get(ch, 0.3) - 1.0
                        if over > 0:
                            c += min(8.0, 3.0 * over)
                if i == 0 and word.startswith("哈基米"):
                    c -= 0.5
                if i + L == n and word.endswith(("曼波", "绿豆", "米")) and is_long[n - 1]:
                    c -= 0.3
                if ui == prev and L > 1:
                    c += 0.25
                if rng is not None:
                    c += rng.uniform(-0.45, 0.45)
                if base + c < best[i + L][ui]:
                    best[i + L][ui] = base + c
                    back[i + L][ui] = (i, prev)
    end = min(range(len(units) + 1), key=lambda u: best[n][u])
    if best[n][end] >= INF:
        return ("哈基米" * n)[:n]
    words: list[str] = []
    i, u = n, end
    while i > 0:
        pi, pu = back[i][u]
        words.append(units[u][0])
        i, u = pi, pu
    return "".join(reversed(words))


def assign_lyrics(notes: list[Note], available: set[str], seed: int = 0,
                  style: str = "mix", capacity: dict[str, float] | None = None
                  ) -> list[list[Syllable]]:
    """返回乐句列表，每个音节已填好 char。seed=0 为默认版本，换 seed 得到另一版词。"""
    bias = STYLE_BIAS.get(style, {})
    units = [(w, c + bias.get(w, 0.0)) for w, c in UNITS if all(ch in available for ch in w)]
    if not any(len(w) == 1 for w, _ in units):
        raise ValueError("声库里至少要有一个能单独使用的字（哈 / 米 / 曼 / 阿）")
    phrases = split_phrases(to_syllables(notes))
    rng = random.Random(seed) if seed else None
    cache: dict[tuple, str] = {}
    for p in phrases:
        # 用量化后的节奏当作键：节奏相同的乐句复用同一句词
        med = float(np.median([s.dur for s in p]))
        key = tuple(int(round(2 * s.dur / med)) for s in p)
        if key not in cache:
            cache[key] = _assign_phrase(p, units, rng, capacity)
        for s, ch in zip(p, cache[key]):
            s.char = ch
    return phrases


def split_spoken(phrases: list[list[Syllable]], below: float = 8.0
                 ) -> tuple[list[list[Syllable]], list[tuple[float, float]]]:
    """把「念白 / 低语」的乐句挑出来：整句音高比全曲主旋律低很多，不是唱出来的旋律。

    这种句子让哈基米去唱会很怪，所以不唱，保留原声。
    返回 (要唱的乐句, 保留原声的时间段列表)。
    """
    pitches = [n.pitch for p in phrases for s in p for n in s.notes]
    weights = [n.dur for p in phrases for s in p for n in s.notes]
    if not pitches:
        return phrases, []
    order = np.argsort(pitches)
    cum = np.cumsum(np.array(weights)[order])
    median = float(np.array(pitches)[order][np.searchsorted(cum, cum[-1] / 2)])
    sung, spoken = [], []
    for p in phrases:
        ps = [n.pitch for s in p for n in s.notes]
        ws = [n.dur for s in p for n in s.notes]
        if float(np.average(ps, weights=ws)) < median - below:
            spoken.append((p[0].start, p[-1].end))
        else:
            sung.append(p)
    if not sung:            # 整首都被判成念白，说明判断失效，全部照常唱
        return phrases, []
    for i, p in enumerate(sung):
        for s in p:
            s.phrase = i
    return sung, spoken


def lyrics_text(phrases: list[list[Syllable]]) -> str:
    return "\n".join("".join(s.char for s in p) for p in phrases)
