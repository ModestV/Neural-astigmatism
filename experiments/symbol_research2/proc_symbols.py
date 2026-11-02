"""Банк процедурных символов для предобучения (модель P).

Каждый из N_CLASSES классов proc_<k> задан детерминированно: спецификацией Spec (внешняя форма,
содержимое, придатки, толщина линии), построенной из seed семейства k // GROUP. Семейство состоит
из базового символа и трех вариантов, каждый из которых отличается от базового ровно одной деталью
(буква, число черт, наличие стрелки, флажка, стойки, черты сверху и т.д.), чтобы модель училась
тонкому различению.

Символы вклеиваются с поворотом на k*90 (augment_symbol_v2), поэтому различия между классами
выбраны инвариантными к повороту: направление стрелки, сторона заливки и подобное в сигнатуру
класса не входят, набор букв исключает пары, путающиеся при повороте (6/9, 0/O, 1/I, U/C, V/A, 7/L).

Отрисовка векторная (cv2, LINE_AA) на каноническом холсте и уменьшение INTER_AREA до заданной
длинной стороны. Результат: серый uint8, белый фон 255, чернила темные, обрезка до чернил.

    spec_for(k)                    спецификация класса
    render(spec, long_side, rng)   один экземпляр символа
    class_name(k)                  'proc_007'
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from functools import lru_cache

import cv2
import numpy as np

N_CLASSES = 300
GROUP = 4  # размер семейства: базовый символ и GROUP-1 вариантов с одной отличающейся деталью
N_FAMILIES = N_CLASSES // GROUP

CAN = 200  # ширина тела на каноническом холсте, px
CANVAS = 5 * CAN
CHARS = "ABCDEFGHKPRSTXY1234"
FONTS = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX)
THICK_FRAC = (0.03, 0.05, 0.075)  # толщина линии в долях ширины тела для thick = 1, 2, 3
LONG_SIDE = (30, 80)  # длинная сторона символа в px (целевой диапазон протокола)

SHAPES = ("circle", "square", "rect", "diamond", "triangle", "hexagon", "oval", "none")
SHAPE_WEIGHTS = (0.2, 0.12, 0.17, 0.09, 0.08, 0.09, 0.1, 0.15)
CONTENTS = ("text", "cross", "diag", "half", "dot", "bars", "empty")
CONTENT_WEIGHTS = (0.42, 0.08, 0.08, 0.1, 0.08, 0.14, 0.1)
MAX_CHARS = {
    "circle": 2,
    "square": 2,
    "rect": 3,
    "diamond": 1,
    "triangle": 1,
    "hexagon": 2,
    "oval": 3,
    "none": 3,
}
# доля полуосей внутренней области содержимого от полуосей тела: (по x, по y, сдвиг по y)
INNER = {
    "circle": (0.62, 0.62, 0.0),
    "square": (0.78, 0.78, 0.0),
    "rect": (0.82, 0.68, 0.0),
    "diamond": (0.42, 0.42, 0.0),
    "triangle": (0.42, 0.42, 0.28),
    "hexagon": (0.68, 0.68, 0.0),
    "oval": (0.7, 0.62, 0.0),
    "none": (1.0, 1.0, 0.0),
}
SIMILAR_SHAPES = {
    "circle": ("hexagon", "oval", "square"),
    "square": ("rect", "circle", "diamond"),
    "rect": ("square", "oval"),
    "diamond": ("square", "hexagon"),
    "triangle": ("diamond", "hexagon"),
    "hexagon": ("circle", "diamond"),
    "oval": ("circle", "rect"),
}


@dataclass(frozen=True)
class Spec:
    shape: str
    aspect: float  # ширина/высота тела
    content: str  # text | cross | diag | half | dot | bars | empty
    text: str
    bars: int
    half: str  # l | r | t | b (в сигнатуру не входит: при повороте классы не различаются)
    font: int
    leads: str  # none | two | one
    ticks: int  # число черт на выводе
    stand: str  # none | stem | T | ground
    arrow: str  # none | diag | out2
    flag: bool
    overline: bool
    thick: int  # 1..3


def signature(s: Spec) -> tuple:
    """Сигнатура класса, инвариантная к повороту (по ней проверяется уникальность)."""
    return (
        s.shape,
        round(s.aspect, 1),
        s.content,
        s.text,
        s.bars if s.content == "bars" else 0,
        s.leads,
        s.ticks,
        s.stand,
        s.arrow,
        s.flag,
        s.overline,
    )


def valid(s: Spec) -> bool:
    if s.shape == "none" and s.content not in ("text", "bars"):
        return False
    if s.content == "text" and not 1 <= len(s.text) <= MAX_CHARS[s.shape]:
        return False
    if s.content == "half" and s.shape in ("none", "triangle"):
        return False
    if s.ticks and s.leads == "none":
        return False
    if s.flag and s.overline:
        return False
    if s.arrow == "diag" and s.content in ("cross", "diag"):
        return False
    if s.shape == "none" and s.stand != "none" and s.overline:
        return False
    if s.shape == "none" and not (
        s.leads != "none" or s.stand != "none" or s.arrow != "none" or s.flag or s.overline
    ):
        return False  # голая буква или черты неотличимы от текста чертежа
    return True


def _pick(rng: random.Random, items: tuple, weights: tuple):
    return rng.choices(items, weights)[0]


def _rand_text(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(CHARS) for _ in range(n))


def _base(rng: random.Random) -> Spec:
    shape = _pick(rng, SHAPES, SHAPE_WEIGHTS)
    aspect = {"rect": rng.uniform(1.5, 2.2), "oval": rng.uniform(1.3, 1.8), "none": 1.5}.get(
        shape, 1.0
    )
    content = _pick(rng, CONTENTS, CONTENT_WEIGHTS)
    if shape == "none":
        content = "text" if rng.random() < 0.8 else "bars"
    n = rng.choice([1, 1, 2, 2, 3]) if content == "text" else 0
    leads = _pick(rng, ("none", "two", "one"), (0.5, 0.35, 0.15))
    return Spec(
        shape=shape,
        aspect=round(aspect, 2),
        content=content,
        text=_rand_text(rng, min(n, MAX_CHARS[shape])),
        bars=rng.randint(1, 3),
        half=rng.choice("lrtb"),
        font=rng.choice(FONTS),
        leads=leads,
        ticks=rng.choice([0, 1, 2]) if leads != "none" and rng.random() < 0.3 else 0,
        stand=_pick(rng, ("none", "stem", "T", "ground"), (0.75, 0.1, 0.08, 0.07)),
        arrow=_pick(rng, ("none", "diag", "out2"), (0.8, 0.1, 0.1)),
        flag=rng.random() < 0.12,
        overline=rng.random() < 0.12,
        thick=rng.choice([1, 2, 2, 3]),
    )


def _mutations(s: Spec, rng: random.Random) -> list[tuple[str, Spec]]:
    """Все допустимые варианты, отличающиеся от s одной деталью: [(вид, спецификация)]."""
    out: list[tuple[str, Spec]] = []
    if s.content == "text":
        i = rng.randrange(len(s.text))
        c = rng.choice([ch for ch in CHARS if ch != s.text[i]])
        out.append(("letter", replace(s, text=s.text[:i] + c + s.text[i + 1 :])))
    if s.content == "bars":
        out.append(("bars", replace(s, bars=s.bars % 3 + 1)))
    if s.content in ("empty", "dot", "cross", "diag", "half"):
        other = rng.choice([c for c in ("empty", "dot", "cross", "diag", "half") if c != s.content])
        out.append(("content", replace(s, content=other)))
    out.append(
        ("arrow", replace(s, arrow="none" if s.arrow != "none" else rng.choice(["diag", "out2"])))
    )
    out.append(("flag", replace(s, flag=not s.flag)))
    out.append(("overline", replace(s, overline=not s.overline)))
    out.append(("stand", replace(s, stand="none" if s.stand != "none" else "stem")))
    if s.stand != "none":
        out.append(
            (
                "stand_kind",
                replace(s, stand=rng.choice([x for x in ("stem", "T", "ground") if x != s.stand])),
            )
        )
    if s.leads != "none":
        out.append(("ticks", replace(s, ticks=s.ticks + 1 if s.ticks < 2 else s.ticks - 1)))
    out.append(
        (
            "leads",
            replace(
                s, leads=rng.choice([x for x in ("none", "two", "one") if x != s.leads]), ticks=0
            ),
        )
    )
    if s.shape in SIMILAR_SHAPES:
        sh = rng.choice(SIMILAR_SHAPES[s.shape])
        asp = {"rect": 1.8, "oval": 1.5}.get(sh, 1.0)
        out.append(("shape", replace(s, shape=sh, aspect=asp)))
    return [(k, m) for k, m in out if valid(m) and signature(m) != signature(s)]


@lru_cache(maxsize=1)
def all_specs() -> tuple[Spec, ...]:
    """Все N_CLASSES спецификаций; семейство f строится из Random(f), результат детерминирован."""
    specs: list[Spec] = []
    seen: set[tuple] = set()
    for f in range(N_FAMILIES):
        rng = random.Random(1000 + f)
        for _ in range(1000):
            base = _base(rng)
            if not valid(base) or signature(base) in seen:
                continue
            muts = _mutations(base, rng)
            by_kind: dict[str, Spec] = {}
            for kind, m in muts:
                if signature(m) not in seen and signature(m) != signature(base):
                    by_kind.setdefault(kind, m)
            kinds = list(by_kind)
            rng.shuffle(kinds)
            chosen: list[Spec] = []
            used = {signature(base)}
            for kd in kinds:
                if signature(by_kind[kd]) not in used:
                    chosen.append(by_kind[kd])
                    used.add(signature(by_kind[kd]))
                if len(chosen) == GROUP - 1:
                    break
            if len(chosen) == GROUP - 1:
                seen |= used
                specs += [base, *chosen]
                break
        else:
            raise RuntimeError(f"не удалось построить семейство {f}")
    return tuple(specs)


def spec_for(k: int) -> Spec:
    return all_specs()[k]


def class_name(k: int) -> str:
    return f"proc_{k:03d}"


def class_names() -> list[str]:
    return [class_name(k) for k in range(N_CLASSES)]


# ------------------------------------------------------------------ отрисовка


def _text_size(text: str, font: int, th: int) -> tuple[int, int]:
    (w, h), base = cv2.getTextSize(text, font, 1.0, th)
    return w, h


def _fill_body(
    img: np.ndarray, shape: str, cx: int, cy: int, hx: int, hy: int, color: int, t: int
) -> None:
    """Контур (t > 0) или заливка (t < 0) тела."""
    aa = cv2.LINE_AA
    if shape in ("circle", "oval"):
        cv2.ellipse(img, (cx, cy), (hx, hy), 0, 0, 360, color, t, aa)
    elif shape in ("square", "rect"):
        cv2.rectangle(img, (cx - hx, cy - hy), (cx + hx, cy + hy), color, t, aa)
    else:
        if shape == "diamond":
            pts = [(cx, cy - hy), (cx + hx, cy), (cx, cy + hy), (cx - hx, cy)]
        elif shape == "triangle":
            pts = [(cx, cy - hy), (cx + hx, cy + hy), (cx - hx, cy + hy)]
        else:  # hexagon, острые углы слева и справа
            pts = [
                (cx + int(hx * np.cos(a)), cy + int(hy * np.sin(a)))
                for a in np.radians(np.arange(0, 360, 60))
            ]
        poly = np.array(pts, np.int32)
        if t < 0:
            cv2.fillPoly(img, [poly], color, aa)
        else:
            cv2.polylines(img, [poly], True, color, t, aa)


def _attach(shape: str, hx: int) -> int:
    """Смещение по x точки присоединения вывода на уровне центра."""
    return hx // 2 if shape == "triangle" else hx


def render(spec: Spec, long_side: float, rng: random.Random) -> np.ndarray:
    """Один экземпляр символа: серый uint8, белый фон, длинная сторона после обрезки long_side px.
    Размеры и длины выводов слегка варьируются от экземпляра к экземпляру (класс не меняется)."""
    img = np.full((CANVAS, CANVAS), 255, np.uint8)
    cx = cy = CANVAS // 2
    t = max(2, round(CAN * THICK_FRAC[spec.thick - 1] * rng.uniform(0.9, 1.1)))
    tt = max(2, round(t * 0.8))
    shape = spec.shape
    asp = spec.aspect * rng.uniform(0.94, 1.06)
    bw = CAN * rng.uniform(0.94, 1.06)
    hx = int(bw / 2)
    hy = int(hx / asp) if shape not in ("triangle", "hexagon") else int(hx * 0.87)
    if shape == "triangle":
        hx = int(hx * 1.08)

    ihx, ihy = INNER[shape][0] * hx, INNER[shape][1] * hy
    icy = cy + int(INNER[shape][2] * hy)
    tw = th_ = 0
    fs = 1.0
    if spec.content == "text":
        w, h = _text_size(spec.text, spec.font, tt)
        fs = min(2 * ihx * 0.92 / w, 2 * ihy * 0.82 / h)
        if shape == "none":
            fs = 2 * ihy * 0.82 / h
            hx = int(max(w * fs / 2 * 1.25, hx * 0.4))
            hy = int(h * fs / 2 * 1.4)
            ihx, ihy = hx, hy
        tw, th_ = int(w * fs), int(h * fs)
    # тело
    if shape != "none":
        _fill_body(img, shape, cx, cy, hx, hy, 0, t)
    # содержимое
    c = spec.content
    if c == "text":
        cv2.putText(
            img, spec.text, (cx - tw // 2, icy + th_ // 2), spec.font, fs, 0, tt, cv2.LINE_AA
        )
    elif c == "cross":
        a, b = int(ihx), int(ihy)
        cv2.line(img, (cx - a, icy - b), (cx + a, icy + b), 0, t, cv2.LINE_AA)
        cv2.line(img, (cx - a, icy + b), (cx + a, icy - b), 0, t, cv2.LINE_AA)
    elif c == "diag":
        a, b = int(ihx * 1.15), int(ihy * 1.15)
        cv2.line(img, (cx - a, icy + b), (cx + a, icy - b), 0, t, cv2.LINE_AA)
    elif c == "half":
        m = np.full_like(img, 255)
        _fill_body(m, shape, cx, cy, hx, hy, 0, -1)
        if spec.half == "l":
            m[:, cx:] = 255
        elif spec.half == "r":
            m[:, :cx] = 255
        elif spec.half == "t":
            m[cy:, :] = 255
        else:
            m[:cy, :] = 255
        np.minimum(img, m, out=img)
    elif c == "dot":
        cv2.circle(img, (cx, icy), max(4, int(0.2 * min(hx, hy) + 6)), 0, -1, cv2.LINE_AA)
    elif c == "bars":
        n = spec.bars
        gap = 2 * ihy / (n + 1)
        for i in range(n):
            y = int(icy - ihy + gap * (i + 1))
            cv2.line(img, (cx - int(ihx), y), (cx + int(ihx), y), 0, t, cv2.LINE_AA)
    # выводы и черты
    ax = _attach(shape, hx)
    ll = int(CAN * 0.4 * rng.uniform(0.85, 1.2))
    if spec.leads != "none":
        cv2.line(img, (cx - ax - ll, cy), (cx - ax, cy), 0, t, cv2.LINE_AA)
        if spec.leads == "two":
            cv2.line(img, (cx + ax, cy), (cx + ax + ll, cy), 0, t, cv2.LINE_AA)
        for i in range(spec.ticks):
            x = cx - ax - int((i + 1) * ll / (spec.ticks + 1))
            cv2.line(
                img,
                (x + int(0.07 * CAN), cy + int(0.13 * CAN)),
                (x - int(0.07 * CAN), cy - int(0.13 * CAN)),
                0,
                t,
                cv2.LINE_AA,
            )
    # придатки
    if spec.stand != "none":
        sl = int(max(0.35 * CAN, 0.9 * hy) * rng.uniform(0.9, 1.15))
        y0, y1 = cy + hy, cy + hy + sl
        cv2.line(img, (cx, y0), (cx, y1), 0, t, cv2.LINE_AA)
        if spec.stand == "T":
            cv2.line(img, (cx - int(0.35 * hx), y1), (cx + int(0.35 * hx), y1), 0, t, cv2.LINE_AA)
        elif spec.stand == "ground":
            for i, f in enumerate((0.5, 0.33, 0.16)):
                y = y1 + i * int(0.12 * CAN)
                cv2.line(img, (cx - int(f * hx), y), (cx + int(f * hx), y), 0, t, cv2.LINE_AA)
    if spec.flag:
        lf = int(0.6 * CAN * rng.uniform(0.9, 1.1))
        top = cy - hy - lf
        cv2.line(img, (cx, cy - hy), (cx, top), 0, t, cv2.LINE_AA)
        cv2.fillPoly(
            img,
            [
                np.array(
                    [
                        (cx, top),
                        (cx, top + int(0.55 * lf)),
                        (cx + int(0.7 * lf), top + int(0.27 * lf)),
                    ],
                    np.int32,
                )
            ],
            0,
            cv2.LINE_AA,
        )
    if spec.overline:
        y = cy - hy - int(0.28 * CAN)
        cv2.line(img, (cx - hx, y), (cx + hx, y), 0, t, cv2.LINE_AA)
    if spec.arrow == "diag":
        cv2.arrowedLine(
            img,
            (cx - int(0.8 * hx), cy + int(0.8 * hy)),
            (cx + int(1.25 * hx), cy - int(1.25 * hy)),
            0,
            t,
            cv2.LINE_AA,
            tipLength=0.28,
        )
    elif spec.arrow == "out2":
        for off in (0, int(0.2 * CAN)):
            p = (cx + int(0.3 * hx) + off, cy - hy - int(0.03 * CAN))
            q = (p[0] + int(0.3 * CAN), p[1] - int(0.3 * CAN))
            cv2.arrowedLine(img, p, q, 0, max(2, t * 3 // 4), cv2.LINE_AA, tipLength=0.35)
    ys, xs = np.where(img < 200)
    img = img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    s = long_side / max(img.shape)
    nh, nw = max(2, round(img.shape[0] * s)), max(2, round(img.shape[1] * s))
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)


def make_bank(n_per_class: int, seed: int) -> dict[int, list[np.ndarray]]:
    """Для каждого класса n_per_class экземпляров разных размеров (LONG_SIDE)."""
    out: dict[int, list[np.ndarray]] = {}
    for k in range(N_CLASSES):
        rng = random.Random(seed * 100003 + k)
        sp = spec_for(k)
        out[k] = [render(sp, rng.uniform(*LONG_SIDE), rng) for _ in range(n_per_class)]
    return out
