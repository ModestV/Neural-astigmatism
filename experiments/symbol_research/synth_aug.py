"""Аугментации синтетики gen v2: перо переменной толщины, анизотропное растяжение, сетки на фонах.

Модуль не зависит от m_yolo_synth и пригоден для других генераторов (например, предобучения
на процедурных символах). Все функции работают с серыми uint8-изображениями (белый фон 255,
чернила темные) и принимают random.Random.

    pen_redraw(img, width, rng)  перерисовка символа пером толщины width по скелету
    stretch(img, rng)            анизотропный масштаб (растяжение вытянутых символов)
    add_grid(tile, rng)          регулярная сетка (потолочная) на фон, на месте
    add_hatch(tile, rng)         диагональная штриховка в случайной области, на месте
    augment_symbol_v2(crop, rng) полный конвейер символа gen v2
"""

from __future__ import annotations

import math
import random

import cv2
import numpy as np
from skimage.morphology import skeletonize

# бинаризация эталона
INK_THR = 160
PAD = 6  # поля вокруг символа на время перерисовки, чтобы толстое перо не обрезалось

# перо
P_KEEP_STROKE = 0.3  # вероятность оставить исходный штрих
W_RANGE = (1, 6)  # допустимая толщина пера, px
W_FRAC = 0.18  # толщина пера не больше этой доли меньшей стороны символа (округление вверх)
FILL_OPEN_K = 2.2  # диаметр ядра открытия для поиска заливок = FILL_OPEN_K * исходный штрих
HOLE_KEEP = 0.45  # минимальная доля площади каждого отверстия (буквы, кольца) после пера
FILL_COMP_RATIO = 0.5  # компонента с долей чернил в рамке выше этого и толстая считается заливкой

# растяжение
ELONGATED_RATIO = 2.5
P_STRETCH = 0.5
STRETCH_RANGE = (1.0, 4.0)
MAX_LONG_SIDE = 320  # растяжение не делает длинную сторону символа больше этого (тайл 640)
STRETCH_MIN_REDRAW = 1.3  # растяжение сильнее этого заставляет перерисовать символ пером
AXIS_SCALE = (0.85, 1.15)
SCALE_RANGE = (0.8, 1.15)
P_BLUR = 0.3

# нормализация контраста вклеиваемого символа (перо w=1, INTER_AREA и размытие светлят чернила)
NORMALIZE_CONTRAST = True
DARK_TRIGGER = 90  # если самый темный пиксель светлее, растянуть контраст
DARK_TARGET = (0, 40)  # целевая яркость самых темных пикселей
DARK_TARGET_BLUR = (30, 80)  # то же для намеренно размытых вариантов (мягче)

# сходство помех с эталонами цели
SIM_SIZE = 48
SIM_THR = 0.8

# сетка
P_GRID_DASH = 0.3
GRID_STEP = (30, 120)
GRID_GRAY = (90, 190)
P_GRID_BLACK = 0.4
P_HATCH = 0.08
HATCH_STEP = (5, 14)


def _binarize(img: np.ndarray) -> np.ndarray:
    return (img < INK_THR).astype(np.uint8)


def _skeleton(ink: np.ndarray) -> np.ndarray:
    return skeletonize(ink.astype(bool)).astype(np.uint8)


def _border(a: np.ndarray, n: int, value: int) -> np.ndarray:
    return cv2.copyMakeBorder(a, n, n, n, n, cv2.BORDER_CONSTANT, value=value)


def _stroke_from(ink: np.ndarray, sk: np.ndarray) -> float:
    """2 * медиана distance transform на скелете (ink и sk уже с полями)."""
    sk_b = sk > 0
    if not sk_b.any():
        return 1.0
    dt = cv2.distanceTransform(ink, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return float(2.0 * np.median(dt[sk_b]))


def stroke_width(img: np.ndarray) -> float:
    """Оценка толщины штриха: 2 * медиана distance transform на скелете (px). Для штриха
    шириной w дает 2*ceil(w/2) (дискретный distance transform)."""
    ink = _binarize(_border(img, 1, 255))
    return _stroke_from(ink, _skeleton(ink)) if ink.any() else 1.0


def _fill_mask(ink: np.ndarray, w0: float) -> np.ndarray:
    """Заливки (плашки, закрашенные части): открытие кругом диаметром ~2.2*w0 плюс толстые
    компоненты с долей чернил в рамке > 0.5."""
    d = max(3, int(math.ceil(FILL_OPEN_K * w0)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
    fill = cv2.morphologyEx(ink, cv2.MORPH_OPEN, k)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n > 1:
        dense = [
            i
            for i in range(1, n)
            if st[i, cv2.CC_STAT_AREA]
            > FILL_COMP_RATIO * st[i, cv2.CC_STAT_WIDTH] * st[i, cv2.CC_STAT_HEIGHT]
        ]
        if dense:
            dt = cv2.distanceTransform(ink, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            for i in dense:
                m = lab == i
                if dt[m].max() >= w0:
                    fill[m] = 1
    return fill


def _holes(ink: np.ndarray) -> list[int]:
    """Площади белых областей внутри символа (без внешнего фона), по возрастанию: признак
    читаемости букв и колец. ink должен иметь белые поля."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - ink, connectivity=4)
    outer = lab[0, 0]
    return sorted(int(st[i, cv2.CC_STAT_AREA]) for i in range(1, n) if i != outer)


def _holes_kept(out: list[int], target: list[int]) -> bool:
    """Все отверстия сохранены и ни одно не уменьшилось сильнее, чем до HOLE_KEEP доли площади."""
    if len(out) < len(target):
        return False
    return all(o >= HOLE_KEEP * t for o, t in zip(out, target, strict=False))


def _pen(sk: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return sk
    if width == 2:
        k = np.ones((2, 2), np.uint8)
    else:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    return cv2.dilate(sk, k)


def max_pen_width(img: np.ndarray, frac: float = W_FRAC) -> int:
    """Допустимая толщина пера: от 1 до W_RANGE[1], не больше frac * меньшая сторона (вверх)."""
    return int(min(W_RANGE[1], max(W_RANGE[0], math.ceil(frac * min(img.shape[:2])))))


class _Prep:
    """Подготовка эталона к перерисовке: бинарная маска, скелет, штрих, заливки, отверстия.
    Не зависит от толщины пера, поэтому считается один раз на эталон."""

    def __init__(self, img: np.ndarray) -> None:
        self.ink = _binarize(_border(img, PAD, 255))
        self.empty = not self.ink.any()
        if self.empty:
            return
        self.sk = _skeleton(self.ink)
        self.w0 = _stroke_from(self.ink, self.sk)
        self.fill = _fill_mask(self.ink, self.w0)
        self.holes = _holes(self.ink)

    def draw(self, width: int | None) -> np.ndarray:
        w = max(1, int(round(self.w0))) if width is None else max(1, int(width))
        while True:
            out = np.maximum(_pen(self.sk, w), self.fill)
            if w <= 1 or _holes_kept(_holes(out), self.holes):
                break
            w -= 1
        return np.where(out > 0, 0, 255).astype(np.uint8)[PAD:-PAD, PAD:-PAD]


def pen_redraw(img: np.ndarray, width: int | None, rng: random.Random | None = None) -> np.ndarray:
    """Перерисовать символ пером толщины width (px) по его скелету.

    Заливки исходного эталона сохраняются (берутся из бинарной маски после открытия), линии
    рисуются пером. width=None: толщина исходного штриха (перерисовка без изменения толщины).
    Если перо стирает или сильно уменьшает отверстия (буквы внутри круга, кольца), толщина
    уменьшается, пока отверстия не сохранят не менее HOLE_KEEP исходной площади.
    Результат: серый uint8 с теми же размерами, что и вход.
    rng сохранен в сигнатуре для единообразия, толщину выбирает вызывающий код.
    """
    prep = _Prep(img)
    return img if prep.empty else prep.draw(width)


def _stretch_params(h: int, w: int, rng: random.Random) -> tuple[float, float, float]:
    """(sx, sy, коэффициент растяжения по длинной оси; 1.0 если не растягивали)."""
    if max(h, w) / max(1, min(h, w)) > ELONGATED_RATIO and rng.random() < P_STRETCH:
        factor = min(rng.uniform(*STRETCH_RANGE), max(1.0, MAX_LONG_SIDE / max(h, w)))
        return (factor, 1.0, factor) if w >= h else (1.0, factor, factor)
    return rng.uniform(*AXIS_SCALE), rng.uniform(*AXIS_SCALE), 1.0


def _resize(img: np.ndarray, sx: float, sy: float) -> np.ndarray:
    h, w = img.shape[:2]
    nw, nh = max(1, int(round(w * sx))), max(1, int(round(h * sy)))
    interp = cv2.INTER_AREA if nw * nh < w * h else cv2.INTER_LINEAR
    return cv2.resize(img, (nw, nh), interpolation=interp)


def stretch(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Анизотропный масштаб. Вытянутый символ (отношение сторон > 2.5) с вероятностью 0.5
    растягивается по длинной оси в 1-4 раза при неизменной короткой; иначе независимый
    масштаб по осям 0.85-1.15."""
    sx, sy, _ = _stretch_params(*img.shape[:2], rng)
    return _resize(img, sx, sy)


class PenBank:
    """Кэш перерисовок эталона пером на исходном масштабе: (эталон, толщина) -> изображение.

    Перерисовка (скелет, заливки, отверстия) самая дорогая часть конвейера, а на исходном
    масштабе эталона она повторяется. Кэш хранится в объекте, а не глобально: создается
    вызывающим генератором (например, в Pool) и живет вместе с ним."""

    def __init__(self) -> None:
        self._prep: dict[int, tuple[np.ndarray, _Prep]] = {}  # id эталона -> (эталон, подготовка)
        self._cache: dict[tuple[int, int | None], np.ndarray] = {}

    def redraw(self, crop: np.ndarray, width: int | None) -> np.ndarray:
        key = (id(crop), width)
        if key not in self._cache:
            if id(crop) not in self._prep:  # ссылка на эталон не дает id переиспользоваться
                self._prep[id(crop)] = (crop, _Prep(crop))
            prep = self._prep[id(crop)][1]
            self._cache[key] = crop if prep.empty else prep.draw(width)
        return self._cache[key]


def augment_symbol_v2(
    crop: np.ndarray, rng: random.Random, bank: PenBank | None = None
) -> np.ndarray | None:
    """Конвейер gen v2: перо переменной толщины (с вероятностью 0.3 исходный штрих), поворот
    k*90, анизотропный масштаб, общий масштаб 0.8-1.15, размытие, обрезка до чернил.

    Обычный символ: перо на исходном масштабе (через bank, если задан), затем масштабы;
    толщина штриха после масштаба меняется на 0.8-1.3 раза. Растянутый вытянутый символ:
    перо применяется после растяжения, чтобы концы не утолщались вместе с длиной, толщина
    при этом точная. bank=None: без кэша (медленнее, результат тот же)."""
    k = rng.randrange(4)
    h, w = crop.shape[:2]
    sx, sy, factor = _stretch_params(h, w, rng)
    s = rng.uniform(*SCALE_RANGE)
    keep = rng.random() < P_KEEP_STROKE
    if factor > 1.0:
        a = _resize(np.rot90(_resize(crop, sx, sy), k).copy(), s, s)
        if not keep:
            a = pen_redraw(a, rng.randint(1, max_pen_width(a)), rng)
        elif factor > STRETCH_MIN_REDRAW:
            # растяжение исказило штрих (концы линейного светильника): вернуть исходную толщину
            a = pen_redraw(a, max(1, int(round(stroke_width(crop) * s))), rng)
    else:
        a = crop
        if not keep:
            wp = rng.randint(1, max_pen_width(crop))
            a = bank.redraw(crop, wp) if bank is not None else pen_redraw(crop, wp, rng)
        a = _resize(np.rot90(a, k).copy(), sx * s, sy * s)
    a = _border(a, 3, 255)
    blurred = rng.random() < P_BLUR
    if blurred:
        a = cv2.GaussianBlur(a, (0, 0), rng.uniform(0.3, 0.8))
    ys, xs = np.where(a < 180)
    if len(ys) == 0:
        return None
    a = a[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].copy()
    return normalize_contrast(a, rng, blurred) if NORMALIZE_CONTRAST else a


def normalize_contrast(a: np.ndarray, rng: random.Random, blurred: bool = False) -> np.ndarray:
    """Если самые темные пиксели светлее DARK_TRIGGER, линейно растянуть так, чтобы они стали
    темными (белый 255 остается). Размытым вариантам целевая яркость мягче."""
    lo = int(a.min())
    if lo <= DARK_TRIGGER:
        return a
    target = rng.uniform(*(DARK_TARGET_BLUR if blurred else DARK_TARGET))
    out = 255.0 - (255.0 - a.astype(np.float32)) * (255.0 - target) / (255.0 - lo)
    return np.clip(out, 0, 255).astype(np.uint8)


def sim_patch(img: np.ndarray, size: int = SIM_SIZE) -> np.ndarray:
    """Обрезка до чернил, масштаб по большей стороне до size с сохранением пропорций, белые
    поля до квадрата size x size, инверсия (чернила положительные), вектор с нулевым средним
    и единичной нормой."""
    ys, xs = np.where(img < 180)
    if len(ys) == 0:
        return np.zeros(size * size, np.float32)
    a = img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = a.shape
    f = size / max(h, w)
    nh, nw = max(1, round(h * f)), max(1, round(w * f))
    a = cv2.resize(a, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size), 255, np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = a
    v = 255.0 - canvas.astype(np.float32).ravel()
    v -= v.mean()
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def max_ncc(cand: np.ndarray, refs: np.ndarray) -> tuple[float, int]:
    """Максимум NCC кандидата (4 поворота на k*90) по эталонам refs (матрица sim_patch)
    и индекс лучшего эталона."""
    best, arg = -1.0, -1
    for k in range(4):
        sc = refs @ sim_patch(np.rot90(cand, k))
        i = int(sc.argmax())
        if sc[i] > best:
            best, arg = float(sc[i]), i
    return best, arg


def exclude_similar(
    cands: list[np.ndarray], refs: list[np.ndarray], thr: float = SIM_THR
) -> tuple[list[np.ndarray], list[tuple[np.ndarray, int, float]]]:
    """Убрать кандидатов (помехи), похожих на любой эталон цели: max NCC по 4 поворотам >= thr.
    Возвращает (оставшиеся, [(исключенный, индекс эталона, NCC)])."""
    if not refs:
        return list(cands), []
    mat = np.stack([sim_patch(r) for r in refs])
    kept, dropped = [], []
    for c in cands:
        sc, i = max_ncc(c, mat)
        if sc >= thr:
            dropped.append((c, i, sc))
        else:
            kept.append(c)
    return kept, dropped


def _dash_mask(n: int, rng: random.Random) -> np.ndarray:
    m = np.zeros(n, bool)
    i, on = rng.randrange(0, 8), True
    d, g = rng.randint(4, 12), rng.randint(3, 8)
    while i < n:
        ln = d if on else g
        if on:
            m[i : i + ln] = True
        i += ln
        on = not on
    return m


def add_grid(tile: np.ndarray, rng: random.Random) -> np.ndarray:
    """Регулярная сетка (потолочная) поверх фона, на месте: шаг 30-120 px, линии 1 px,
    серые или черные, иногда пунктир. Иногда только одно семейство линий. Возвращает tile."""
    h, w = tile.shape[:2]
    color = 0 if rng.random() < P_GRID_BLACK else rng.randint(*GRID_GRAY)
    dashed = rng.random() < P_GRID_DASH
    sx = rng.randint(*GRID_STEP)
    sy = sx if rng.random() < 0.6 else rng.randint(*GRID_STEP)
    ox, oy = rng.randrange(sx), rng.randrange(sy)
    one_way = rng.random() < 0.1
    for x in range(ox, w, sx):
        col = tile[:, x]
        m = _dash_mask(h, rng) if dashed else slice(None)
        col[m] = np.minimum(col[m], color)
    if not one_way:
        for y in range(oy, h, sy):
            row = tile[y, :]
            m = _dash_mask(w, rng) if dashed else slice(None)
            row[m] = np.minimum(row[m], color)
    return tile


def add_hatch(tile: np.ndarray, rng: random.Random) -> np.ndarray:
    """Диагональная штриховка тонкими линиями в случайном прямоугольнике, на месте."""
    h, w = tile.shape[:2]
    rw, rh = rng.randint(60, w // 2), rng.randint(60, h // 2)
    x0, y0 = rng.randrange(0, w - rw), rng.randrange(0, h - rh)
    step = rng.randint(*HATCH_STEP)
    layer = np.full((rh, rw), 255, np.uint8)
    color = rng.choice([0, 80, 130])
    flip = rng.random() < 0.5
    for k in range(-rh, rw, step):
        p, q = ((k, 0), (k + rh, rh)) if not flip else ((k + rh, 0), (k, rh))
        cv2.line(layer, p, q, color, 1)
    reg = tile[y0 : y0 + rh, x0 : x0 + rw]
    np.minimum(reg, layer, out=reg)
    return tile
