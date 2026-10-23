"""Шаг 1 плана: извлечение векторных примитивов листа PDF или SVG.

Примитив — один элемент пути из `page.get_drawings()` (отрезок, кривая Безье, прямоугольник,
четырёхугольник) или одно слово текста из `page.get_text("rawdict")` (фрагмент текста режется по
пробелам). Формат описан в разделе 3 `PLAN.md`.

Координаты — видимые, как на экране и на растре CVAT: единицы страницы (pt), начало слева сверху,
ось Y вниз, поворот страницы `/Rotate` уже применён (точка × `page.rotation_matrix`).
PyMuPDF отдаёт и пути, и текст в координатах неповёрнутой страницы, поэтому поворот делаем сами.

Идентификаторы: `<лист>/<номер пути>/<номер элемента>` и `<лист>/t/<номер span>/<номер слова>`.
Белые маски и фон ячеек тоже извлекаются (их отличает `is_visible`). Идентификаторы стабильны,
пока не меняются PDF и версия PyMuPDF; поэтому вместе с примитивами храним `sha256` и версию.

Только PyMuPDF и стандартная библиотека: numpy в проекте пока нет (см. «Что обсудить», п. 2).
Точки для сравнения формы (`sample_points`) считаются по запросу, а не для всего листа сразу.

Запуск на папке с чертежами — сводка по листам, время и (с `--out`) примитивы в JSON по листам:
    python extract.py <папка или файлы ...> [--json сводка.json] [--out data/primitives/sheets]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

Point = tuple[float, float]
Box = tuple[float, float, float, float]  # x, y, w, h

# Залитый четырёхугольник уже этого (pt) и длиннее в THIN_FILL_ASPECT раз считаем линией (п. 8).
THIN_FILL_MAX_WIDTH = 1.0
THIN_FILL_ASPECT = 5.0


@dataclass(slots=True)
class Primitive:
    """Один примитив листа. `path`/`item` — номера в `get_drawings()`, у текста `path = None`."""

    id: str
    kind: str  # line | cubic | rect | quad | text («quad» — четырёхугольник `qu`, не кривая)
    points: tuple[Point, ...]
    bbox: Box
    style: dict
    layer: str | None
    seqno: int | None
    path: int | None
    item: int
    text: str | None = None

    def to_dict(self) -> dict:
        data = {
            "id": self.id,
            "kind": self.kind,
            "points": [[round(x, 4), round(y, 4)] for x, y in self.points],
            "bbox": dict(zip("xywh", (round(v, 4) for v in self.bbox))),
            "style": self.style,
            "layer": self.layer,
            "seqno": self.seqno,
        }
        if self.text is not None:
            data["text"] = self.text
        return data


class GridIndex:
    """Индекс рамок по равномерной сетке: какие рамки пересекают запрос.

    Длинные элементы (стены, рамка листа), которые заняли бы больше `max_cells` клеток, хранятся
    отдельным списком и проверяются при каждом запросе — их немного.
    """

    def __init__(self, bboxes: list[Box], cell: float, max_cells: int = 64) -> None:
        self.bboxes = bboxes
        self.cell = float(cell)
        self.cells: dict[tuple[int, int], list[int]] = {}
        self.big: list[int] = []
        for i, (x, y, w, h) in enumerate(bboxes):
            cx0, cy0, cx1, cy1 = self._range(x, y, w, h)
            if (cx1 - cx0 + 1) * (cy1 - cy0 + 1) > max_cells:
                self.big.append(i)
                continue
            for cx in range(cx0, cx1 + 1):
                for cy in range(cy0, cy1 + 1):
                    self.cells.setdefault((cx, cy), []).append(i)

    def _range(self, x: float, y: float, w: float, h: float) -> tuple[int, int, int, int]:
        c = self.cell
        return (math.floor(x / c), math.floor(y / c),
                math.floor((x + w) / c), math.floor((y + h) / c))

    def query(self, box: Box) -> list[int]:
        """Номера рамок, пересекающих `box` (касание считается), по возрастанию."""
        qx, qy, qw, qh = box
        cx0, cy0, cx1, cy1 = self._range(qx, qy, qw, qh)
        found: set[int] = set()
        for cx in range(cx0, cx1 + 1):
            for cy in range(cy0, cy1 + 1):
                found.update(self.cells.get((cx, cy), ()))
        found.update(self.big)
        return sorted(i for i in found if _intersects(self.bboxes[i], box))


def _intersects(a: Box, b: Box) -> bool:
    return (a[0] <= b[0] + b[2] and b[0] <= a[0] + a[2]
            and a[1] <= b[1] + b[3] and b[1] <= a[1] + a[3])


@dataclass
class PagePrimitives:
    """Все примитивы листа и сведения, которые нужны, чтобы проверить их идентификаторы позже."""

    sheet: str
    source: str
    sha256: str
    pymupdf: str
    width: float  # размер видимой страницы, pt
    height: float
    rotation: int
    primitives: list[Primitive]
    seconds: float
    index: GridIndex = field(repr=False, default=None)  # type: ignore[assignment]
    _by_id: dict[str, Primitive] | None = field(repr=False, default=None)

    def __post_init__(self) -> None:
        if self.index is None:
            cell = max(self.width, self.height) / 256 or 1.0
            self.index = GridIndex([p.bbox for p in self.primitives], cell)

    def by_id(self) -> dict[str, Primitive]:
        if self._by_id is None:
            self._by_id = {p.id: p for p in self.primitives}
        return self._by_id

    def query(self, box: Box) -> list[Primitive]:
        """Примитивы, рамки которых пересекают `box` (в видимых координатах)."""
        return [self.primitives[i] for i in self.index.query(box)]


# ---------------------------------------------------------------------------------------------
# Открытие файлов


def file_sha256(path: Path) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def open_document(path: Path) -> pymupdf.Document:
    """PDF открываем как есть, SVG — переводим в PDF (PyMuPDF делает это сам, размер тот же)."""
    doc = pymupdf.open(path)
    if doc.is_pdf:
        return doc
    pdf = pymupdf.open("pdf", doc.convert_to_pdf())
    doc.close()
    return pdf


# ---------------------------------------------------------------------------------------------
# Геометрия


def _cubic_bbox(p0: Point, p1: Point, p2: Point, p3: Point) -> Box:
    """Точная рамка кубической кривой: концы и экстремумы (корни производной)."""
    xs, ys = [p0[0], p3[0]], [p0[1], p3[1]]
    for axis, out in ((0, xs), (1, ys)):
        a0, a1, a2, a3 = p0[axis], p1[axis], p2[axis], p3[axis]
        # B'(t)/3 = a t² + b t + c
        a = -a0 + 3 * a1 - 3 * a2 + a3
        b = 2 * (a0 - 2 * a1 + a2)
        c = a1 - a0
        roots: list[float] = []
        if abs(a) < 1e-12:
            if abs(b) > 1e-12:
                roots.append(-c / b)
        else:
            disc = b * b - 4 * a * c
            if disc >= 0:
                sq = math.sqrt(disc)
                roots += [(-b + sq) / (2 * a), (-b - sq) / (2 * a)]
        for t in roots:
            if 0 < t < 1:
                u = 1 - t
                out.append(u * u * u * a0 + 3 * u * u * t * a1
                           + 3 * u * t * t * a2 + t * t * t * a3)
    return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)


def _points_bbox(points: tuple[Point, ...]) -> Box:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)


def _cubic_at(p: tuple[Point, ...], t: float) -> Point:
    u = 1 - t
    a, b, c, d = u * u * u, 3 * u * u * t, 3 * u * t * t, t * t * t
    return (a * p[0][0] + b * p[1][0] + c * p[2][0] + d * p[3][0],
            a * p[0][1] + b * p[1][1] + c * p[2][1] + d * p[3][1])


def outline(prim: Primitive, step: float = 0.5) -> list[Point]:
    """Ломаная, повторяющая примитив; кривые разбиваются мельче `step`."""
    pts = prim.points
    if prim.kind == "line":
        return list(pts)
    if prim.kind in ("rect", "quad", "text"):
        return [*pts, pts[0]]
    # cubic: длина по контрольной ломаной — оценка сверху
    est = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
    n = min(4000, max(16, 4 * math.ceil(est / max(step, 1e-6))))
    return [_cubic_at(pts, k / n) for k in range(n + 1)]


def resample(poly: list[Point], step: float) -> list[Point]:
    """Точки на ломаной через равные отрезки длины не больше `step`, концы включены."""
    lengths = [math.dist(a, b) for a, b in zip(poly, poly[1:])]
    total = sum(lengths)
    if total == 0:
        return [poly[0]]
    n = max(1, math.ceil(total / step - 1e-9))
    out = [poly[0]]
    seg, start = 0, 0.0  # текущий отрезок ломаной и длина пути до его начала
    for k in range(1, n):
        s = total * k / n
        while seg < len(lengths) - 1 and start + lengths[seg] < s:
            start += lengths[seg]
            seg += 1
        t = (s - start) / lengths[seg] if lengths[seg] else 0.0
        (x0, y0), (x1, y1) = poly[seg], poly[seg + 1]
        out.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    out.append(poly[-1])
    return out


def sample_points(prim: Primitive, step: float = 0.5) -> list[Point]:
    """Точки примитива с шагом не больше `step` (по длине). Текст — по контуру его рамки."""
    return resample(outline(prim, step / 4), step)


# ---------------------------------------------------------------------------------------------
# Извлечение


def _thin_fill_line(corners: list[Point]) -> tuple[Point, Point, float] | None:
    """Узкий залитый четырёхугольник → (начало, конец, толщина) его оси; иначе None."""
    if len(corners) != 4:
        return None
    sides = [math.dist(corners[k], corners[(k + 1) % 4]) for k in range(4)]
    # пары противоположных сторон: (0, 2) и (1, 3); короткая пара — торцы «линии»
    if sides[0] + sides[2] <= sides[1] + sides[3]:
        caps, length = (0, 2), (sides[1] + sides[3]) / 2
    else:
        caps, length = (1, 3), (sides[0] + sides[2]) / 2
    width = (sides[caps[0]] + sides[caps[1]]) / 2
    if width > THIN_FILL_MAX_WIDTH or length < THIN_FILL_ASPECT * max(width, 1e-6):
        return None
    if abs(sides[caps[0]] - sides[caps[1]]) > 0.25 * max(width, 1e-6) + 1e-6:
        return None  # не похоже на полосу постоянной ширины
    mids = []
    for k in caps:
        a, b = corners[k], corners[(k + 1) % 4]
        mids.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
    start, end = sorted(mids)  # у залитой полосы нет направления: концы по порядку x, затем y
    return start, end, width


def _closed_corners(items: list, tp) -> list[Point] | None:
    """Углы пути из одного `re`/`qu` или из 4 отрезков, идущих цепочкой по кругу."""
    if len(items) == 1 and items[0][0] == "re":
        r = items[0][1]
        return [tp(r.x0, r.y0), tp(r.x1, r.y0), tp(r.x1, r.y1), tp(r.x0, r.y1)]
    if len(items) == 1 and items[0][0] == "qu":
        q = items[0][1]
        return [tp(c.x, c.y) for c in (q.ul, q.ur, q.lr, q.ll)]
    if len(items) == 4 and all(it[0] == "l" for it in items):
        for k in range(4):
            if abs(items[k][2] - items[(k + 1) % 4][1]) > 1e-3:
                return None
        return [tp(it[1].x, it[1].y) for it in items]
    return None


def _is_white(color) -> bool:
    return color is not None and all(float(c) >= 0.95 for c in color)


def is_visible(prim: Primitive) -> bool:
    """Видно ли примитив на белой бумаге: есть не белая обводка или не белая заливка.

    Белые и почти белые фигуры — маски поверх линий и фон ячеек таблиц (9_tdm): они есть в PDF,
    но к знаку не относятся.
    """
    if prim.kind == "text":
        return not _is_white(prim.style.get("color"))
    kind = prim.style.get("type") or ""
    stroke = "s" in kind and prim.style.get("stroke") is not None
    fill = "f" in kind and prim.style.get("fill") is not None
    return ((stroke and not _is_white(prim.style["stroke"]))
            or (fill and not _is_white(prim.style["fill"])))


def _srgb(value: int) -> list[float]:
    """Цвет текста PyMuPDF (целое 0xRRGGBB) → [r, g, b] от 0 до 1, как у путей."""
    return [round(((value >> s) & 255) / 255, 4) for s in (16, 8, 0)]


def _words(chars: list[dict]) -> list[list[dict]]:
    """Символы фрагмента, разбитые на слова: пробельные символы — разделители."""
    words: list[list[dict]] = []
    current: list[dict] = []
    for ch in chars:
        if ch["c"].isspace():
            if current:
                words.append(current)
                current = []
        else:
            current.append(ch)
    if current:
        words.append(current)
    return words


def _rgb(color) -> list[float] | None:
    return None if color is None else [round(float(c), 4) for c in color]


def extract_page(path: Path | str, sheet: str | None = None, page_no: int = 0) -> PagePrimitives:
    """Все примитивы одной страницы PDF или SVG в видимых координатах."""
    path = Path(path)
    sheet = sheet or path.stem
    started = time.perf_counter()
    doc = open_document(path)
    try:
        page = doc[page_no]
        m = page.rotation_matrix
        ma, mb, mc, md, me, mf = m.a, m.b, m.c, m.d, m.e, m.f

        def tp(x: float, y: float) -> Point:
            return (ma * x + mc * y + me, mb * x + md * y + mf)

        prims: list[Primitive] = []
        for pi, d in enumerate(page.get_drawings()):
            style = {
                "type": d.get("type"),
                "stroke": _rgb(d.get("color")),
                "fill": _rgb(d.get("fill")),
                "width": float(d.get("width") or 0.0),
                "dashes": d.get("dashes"),
                "closePath": bool(d.get("closePath")),
            }
            layer = d.get("layer") or None
            seqno = d.get("seqno")
            items = d["items"]
            # Белая узкая заливка — маска поверх линий («ластик»), её линией не считаем.
            if d.get("type") == "f" and not _is_white(d.get("fill")):
                corners = _closed_corners(items, tp)
                thin = _thin_fill_line(corners) if corners else None
                if thin:
                    a, b, width = thin
                    line_style = {**style, "width": width, "fill_as_line": True}
                    prims.append(Primitive(f"{sheet}/{pi}/0", "line", (a, b), _points_bbox((a, b)),
                                           line_style, layer, seqno, pi, 0))
                    continue
            for ii, it in enumerate(items):
                op = it[0]
                if op == "l":
                    kind, pts = "line", (tp(it[1].x, it[1].y), tp(it[2].x, it[2].y))
                elif op == "c":
                    kind, pts = "cubic", tuple(tp(q.x, q.y) for q in it[1:5])
                elif op == "re":
                    r = it[1]
                    kind = "rect"
                    pts = (tp(r.x0, r.y0), tp(r.x1, r.y0), tp(r.x1, r.y1), tp(r.x0, r.y1))
                elif op == "qu":
                    q = it[1]
                    kind, pts = "quad", tuple(tp(c.x, c.y) for c in (q.ul, q.ur, q.lr, q.ll))
                else:  # неизвестный оператор: пропускаем, номер элемента сохраняется
                    continue
                bbox = _cubic_bbox(*pts) if kind == "cubic" else _points_bbox(pts)
                prims.append(Primitive(f"{sheet}/{pi}/{ii}", kind, pts, bbox, style, layer,
                                       seqno, pi, ii))

        # Текст: фрагмент (span) режем на слова по пробелам. Иначе знак и его описание, набранные
        # одной строкой через пробелы («VP      INDICATES …» в 02_renee), — один примитив.
        span_no = -1
        for block in page.get_text("rawdict")["blocks"]:
            if block.get("type", 0) != 0:
                continue
            for line in block["lines"]:
                dx, dy = line.get("dir", (1.0, 0.0))
                vdir = (round(ma * dx + mc * dy, 6), round(mb * dx + md * dy, 6))
                for span in line["spans"]:
                    span_no += 1
                    style = {"font": span.get("font"), "size": round(span.get("size", 0.0), 3),
                             "color": _srgb(span.get("color", 0)), "dir": vdir}
                    for word_no, chars in enumerate(_words(span.get("chars", []))):
                        x0 = min(c["bbox"][0] for c in chars)
                        y0 = min(c["bbox"][1] for c in chars)
                        x1 = max(c["bbox"][2] for c in chars)
                        y1 = max(c["bbox"][3] for c in chars)
                        pts = (tp(x0, y0), tp(x1, y0), tp(x1, y1), tp(x0, y1))
                        prims.append(Primitive(f"{sheet}/t/{span_no}/{word_no}", "text", pts,
                                               _points_bbox(pts), style, None, None, None, word_no,
                                               "".join(c["c"] for c in chars)))
        width, height, rotation = page.rect.width, page.rect.height, page.rotation
    finally:
        doc.close()
    result = PagePrimitives(sheet, str(path), file_sha256(path), pymupdf.VersionBind, width,
                            height, rotation, prims, 0.0)
    result.seconds = time.perf_counter() - started  # вместе с построением индекса
    return result


def summary(page: PagePrimitives) -> dict:
    """Короткая сводка по листу для отчёта."""
    kinds = Counter(p.kind for p in page.primitives)
    return {
        "sheet": page.sheet,
        "rotation": page.rotation,
        "size_pt": [round(page.width, 2), round(page.height, 2)],
        "paths": len({p.path for p in page.primitives if p.path is not None}),
        "primitives": len(page.primitives),
        "kinds": dict(sorted(kinds.items())),
        "fill_as_line": sum(1 for p in page.primitives if p.style.get("fill_as_line")),
        "layers": len({p.layer for p in page.primitives if p.layer}),
        "seconds": round(page.seconds, 2),
    }


def save_page(page: PagePrimitives, path: Path | str) -> None:
    """Записать примитивы листа в JSON (компактно: на плотный лист — десятки МБ).

    Вместе с примитивами пишем `sha256` исходного файла и версию PyMuPDF: id примитивов верны,
    только пока не поменялись ни PDF, ни PyMuPDF (PLAN.md, «Риски»). Координаты — pt видимой
    страницы, округлены до 1e-4.
    """
    data = {
        "sheet": page.sheet,
        "source": Path(page.source).name,
        "sha256": page.sha256,
        "pymupdf": page.pymupdf,
        "units": "pt",
        "width": page.width,
        "height": page.height,
        "rotation": page.rotation,
        "primitives": [p.to_dict() for p in page.primitives],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def _path_item(prim_id: str) -> tuple[int | None, int]:
    """Номера из id: `<лист>/<путь>/<элемент>` → (путь, элемент), у текста → (None, слово)."""
    head, second, third = prim_id.rsplit("/", 2)
    if head.endswith("/t"):  # текст: <лист>/t/<фрагмент>/<слово>
        return None, int(third)
    return int(second), int(third)


def load_page(path: Path | str, source: Path | str | None = None) -> PagePrimitives:
    """Прочитать лист, записанный `save_page`.

    Если дан исходный PDF/SVG, проверяем, что его `sha256` и текущая версия PyMuPDF совпадают
    с записанными; иначе id примитивов могли «поплыть» — ValueError.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if source is not None:
        if file_sha256(Path(source)) != data["sha256"]:
            raise ValueError(f"{path}: sha256 файла {source} не совпадает с записанным")
        if pymupdf.VersionBind != data["pymupdf"]:
            raise ValueError(f"{path}: записано PyMuPDF {data['pymupdf']}, "
                             f"а установлено {pymupdf.VersionBind}")
    styles: dict[str, dict] = {}  # одинаковые стили — один объект, как после извлечения
    prims = []
    for d in data["primitives"]:
        key = json.dumps(d["style"], sort_keys=True)
        style = styles.setdefault(key, d["style"])
        if isinstance(style.get("dir"), list):
            style["dir"] = tuple(style["dir"])
        b = d["bbox"]
        path_idx, item = _path_item(d["id"])
        prims.append(Primitive(d["id"], d["kind"], tuple((x, y) for x, y in d["points"]),
                               (b["x"], b["y"], b["w"], b["h"]), style, d["layer"], d["seqno"],
                               path_idx, item, d.get("text")))
    return PagePrimitives(data["sheet"], data["source"], data["sha256"], data["pymupdf"],
                          data["width"], data["height"], data["rotation"], prims, 0.0)


def find_sources(paths: list[Path]) -> list[Path]:
    """PDF и SVG из списка файлов и папок (папки — рекурсивно), по алфавиту."""
    out: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(q for q in p.rglob("*") if q.suffix.lower() in (".pdf", ".svg"))
        else:
            out.append(p)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("paths", nargs="+", type=Path, help="PDF, SVG или папки с ними")
    parser.add_argument("--json", type=Path, help="куда записать сводку")
    parser.add_argument("--out", type=Path,
                        help="папка для примитивов: по файлу <лист>.json на лист")
    args = parser.parse_args(argv)
    rows = []
    for src in find_sources(args.paths):
        page = extract_page(src)
        row = summary(page)
        rows.append(row)
        saved = ""
        if args.out:
            target = args.out / f"{page.sheet}.json"
            save_page(page, target)
            saved = f"  → {target.name} {target.stat().st_size / 2**20:.1f} МБ"
        print(f"{row['sheet']:42s} {row['primitives']:7d} прим. {row['paths']:6d} путей "
              f"rot {row['rotation']:3d}  {row['kinds']}  fill→line {row['fill_as_line']}  "
              f"слоёв {row['layers']}  {row['seconds']:.2f} с{saved}", flush=True)
    if args.json:
        args.json.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
