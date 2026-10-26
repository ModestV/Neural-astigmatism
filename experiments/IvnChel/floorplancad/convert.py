"""Конвертер FloorPlanCAD → форматы проекта: примитивы листа, разметка примитивов, ground_truth.

FloorPlanCAD (https://floorplancad.github.io, лицензия CC BY-NC 4.0) — планы в SVG с разметкой
каждого элемента: атрибут `semantic-id` — класс (исходная нумерация 1…35), `instance-id` —
номер экземпляра на листе (`-1` у «фоновых» классов: стены, ограждения, парковка и т. п.).
Формат исходных файлов (проверен на всех 5502 листах тестовой части):

- лист — квадрат `viewBox="0 0 100 100"`, ось Y вниз, вложенных групп нет;
- `<g inkscape:label="…">` — слой CAD, внутри только `path`, `circle`, `ellipse`, `text`;
- каждый `path` — один отрезок `M x,y L x,y` или одна дуга `M x,y A rx,ry φ large,sweep x,y`;
- поворот задаёт только `rotate(a, x, y)` у `ellipse` и `text`;
- толщина линий везде одна (`stroke-width="0.1"`): авторы набора её стёрли, цвет сохранён.

Что пишем (все форматы — как в `experiments/IvnChel/primitives/`, см. `PLAN.md`, раздел 3):

1. Примитивы листа — тот же JSON, что `extract.save_page`, читается `extract.load_page`.
   Дуги, окружности и эллипсы переводятся в кривые Безье (не больше 90° на кривую), как это
   делает PyMuPDF, поэтому код, написанный для PDF, работает и здесь. Id —
   `<лист>/<номер элемента>/<номер кривой>`, у текста `<лист>/t/<номер элемента>/0`.
2. Разметка примитивов — `templates` (образцы), `objects` (экземпляры), `stuff` (фон).
   Легенды в FloorPlanCAD нет, поэтому образец выбираем сами: для каждого класса, у которого на
   листе не меньше двух экземпляров, — самый верхний (затем самый левый) экземпляр.
3. Записи для `samples/ground_truth.json`: рамка экземпляра, `legend: true` у образца,
   `angle: null` — поворот в наборе не размечен.

Классы переводим в стандартную нумерацию статей (1–30 — «штучные», 31–35 — фон) по таблице
`RemapDict` и `AnnoList` из CADTransformer (config/anno_config.py); таблица совпадает со слоями CAD
в данных (`STAIR` → stairs, `空调` → airconditioner, `栏杆` → railing и т. д.).

Только стандартная библиотека. Запуск:
    python convert.py <папка или SVG ...> --out <папка> [--limit N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

Point = tuple[float, float]
Box = tuple[float, float, float, float]  # x, y, w, h

SVG_NS = "{http://www.w3.org/2000/svg}"
INKSCAPE_LABEL = "{http://www.inkscape.org/namespaces/inkscape}label"

# ---------------------------------------------------------------------------------------------
# Классы


@dataclass(frozen=True)
class FpClass:
    """Класс FloorPlanCAD: исходный номер в SVG, стандартный номер, имя, «штучный» ли."""

    raw_id: int
    std_id: int
    name: str
    thing: bool

    @property
    def slug(self) -> str:
        """Ключ для `ground_truth.json`: `single door` → `single_door`."""
        return self.name.lower().replace(" ", "_")


# Стандартная нумерация (CADTransformer AnnoList, SymPoint SVG_CATEGORIES).
STD_NAMES = [
    "single door", "double door", "sliding door", "folding door", "revolving door",
    "rolling door", "window", "bay window", "blind window", "opening symbol", "sofa", "bed",
    "chair", "table", "TV cabinet", "Wardrobe", "cabinet", "gas stove", "sink", "refrigerator",
    "airconditioner", "bath", "bath tub", "washing machine", "squat toilet", "urinal", "toilet",
    "stairs", "elevator", "escalator", "row chairs", "parking spot", "wall", "curtain wall",
    "railing",
]
# Исходный номер в SVG → стандартный (CADTransformer RemapDict, без фона 0).
RAW_TO_STD = {
    3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7, 10: 8, 11: 9, 12: 10, 13: 11, 14: 12, 15: 13,
    16: 14, 17: 15, 18: 16, 19: 17, 20: 20, 21: 21, 22: 18, 23: 19, 24: 22, 25: 23, 26: 24,
    27: 25, 28: 26, 29: 27, 30: 28, 31: 29, 32: 30, 33: 35, 34: 31, 35: 32, 1: 33, 2: 34,
}
CLASSES: dict[int, FpClass] = {
    raw: FpClass(raw, std, STD_NAMES[std - 1], std <= 30) for raw, std in RAW_TO_STD.items()
}

# ---------------------------------------------------------------------------------------------
# Примитивы


@dataclass(slots=True)
class Primitive:
    """Примитив листа; поля и JSON — как у `extract.Primitive`, плюс исходная разметка."""

    id: str
    kind: str  # line | cubic | text
    points: tuple[Point, ...]
    bbox: Box
    style: dict
    layer: str | None
    seqno: int  # номер элемента SVG в порядке документа
    text: str | None = None
    semantic: int | None = None  # исходный `semantic-id`
    instance: int | None = None  # `instance-id`

    def to_dict(self) -> dict:
        data = {
            "id": self.id,
            "kind": self.kind,
            "points": [[round(x, 6), round(y, 6)] for x, y in self.points],
            "bbox": dict(zip("xywh", (round(v, 6) for v in self.bbox))),
            "style": self.style,
            "layer": self.layer,
            "seqno": self.seqno,
        }
        if self.text is not None:
            data["text"] = self.text
        return data


@dataclass(slots=True)
class Sheet:
    """Лист FloorPlanCAD: примитивы в порядке документа и сведения об исходном файле."""

    sheet: str
    source: str
    sha256: str
    width: float
    height: float
    primitives: list[Primitive]


def cubic_at(p: tuple[Point, ...], t: float) -> Point:
    """Точка кубической кривой Безье при параметре t."""
    s = 1 - t
    a, b, c, d = s * s * s, 3 * s * s * t, 3 * s * t * t, t * t * t
    return (a * p[0][0] + b * p[1][0] + c * p[2][0] + d * p[3][0],
            a * p[0][1] + b * p[1][1] + c * p[2][1] + d * p[3][1])


def _cubic_extrema(a: float, b: float, c: float, d: float) -> list[float]:
    """Параметры t ∈ (0, 1), где производная одной координаты кривой равна нулю."""
    qa = -a + 3 * b - 3 * c + d
    qb = 2 * (a - 2 * b + c)
    qc = b - a
    if abs(qa) < 1e-12:
        return [-qc / qb] if abs(qb) > 1e-12 and 0 < -qc / qb < 1 else []
    disc = qb * qb - 4 * qa * qc
    if disc < 0:
        return []
    r = math.sqrt(disc)
    return [t for t in ((-qb + r) / (2 * qa), (-qb - r) / (2 * qa)) if 0 < t < 1]


def bbox_of(points: tuple[Point, ...], cubic: bool) -> Box:
    """Рамка ломаной или точная рамка кубической кривой (по экстремумам, а не по опорным точкам)."""
    pts = list(points)
    if cubic:
        ts = _cubic_extrema(*(p[0] for p in points)) + _cubic_extrema(*(p[1] for p in points))
        pts = [points[0], points[3]] + [cubic_at(points, t) for t in ts]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)


def ellipse_arc_cubics(cx: float, cy: float, rx: float, ry: float, phi: float, theta: float,
                       dtheta: float) -> list[tuple[Point, Point, Point, Point]]:
    """Дуга эллипса (центр, полуоси, поворот φ, начальный угол, размах; радианы) → кривые Безье.

    Кривая — не больше 90°: так делает PyMuPDF, ошибка не больше 2,7e-4 радиуса.
    """
    n = max(1, math.ceil(abs(dtheta) / (math.pi / 2) - 1e-9))
    step = dtheta / n
    k = 4 / 3 * math.tan(step / 4)
    cos_p, sin_p = math.cos(phi), math.sin(phi)

    def point(t: float) -> Point:
        x, y = rx * math.cos(t), ry * math.sin(t)
        return cx + x * cos_p - y * sin_p, cy + x * sin_p + y * cos_p

    def deriv(t: float) -> Point:
        x, y = -rx * math.sin(t), ry * math.cos(t)
        return x * cos_p - y * sin_p, x * sin_p + y * cos_p

    out = []
    for i in range(n):
        t0, t1 = theta + i * step, theta + (i + 1) * step
        p0, p3 = point(t0), point(t1)
        d0, d1 = deriv(t0), deriv(t1)
        out.append((p0, (p0[0] + k * d0[0], p0[1] + k * d0[1]),
                    (p3[0] - k * d1[0], p3[1] - k * d1[1]), p3))
    return out


def _angle(ux: float, uy: float, vx: float, vy: float) -> float:
    return math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)


def svg_arc_cubics(p0: Point, rx: float, ry: float, phi_deg: float, large: bool, sweep: bool,
                   p1: Point) -> list[tuple[Point, Point, Point, Point]] | None:
    """Дуга SVG (`A`) → кривые Безье; `None`, если дуга вырождена в отрезок (SVG 1.1, F.6)."""
    if p0 == p1:
        return []
    rx, ry = abs(rx), abs(ry)
    if rx == 0 or ry == 0:
        return None
    phi = math.radians(phi_deg)
    cos_p, sin_p = math.cos(phi), math.sin(phi)
    dx, dy = (p0[0] - p1[0]) / 2, (p0[1] - p1[1]) / 2
    x1 = cos_p * dx + sin_p * dy
    y1 = -sin_p * dx + cos_p * dy
    lam = (x1 / rx) ** 2 + (y1 / ry) ** 2
    if lam > 1:  # радиусы малы — растягиваем, как требует спецификация
        rx, ry = rx * math.sqrt(lam), ry * math.sqrt(lam)
    num = rx * rx * ry * ry - rx * rx * y1 * y1 - ry * ry * x1 * x1
    den = rx * rx * y1 * y1 + ry * ry * x1 * x1
    coef = math.sqrt(max(0.0, num / den))
    if large == sweep:
        coef = -coef
    cxp, cyp = coef * rx * y1 / ry, -coef * ry * x1 / rx
    cx = cos_p * cxp - sin_p * cyp + (p0[0] + p1[0]) / 2
    cy = sin_p * cxp + cos_p * cyp + (p0[1] + p1[1]) / 2
    ux, uy = (x1 - cxp) / rx, (y1 - cyp) / ry
    vx, vy = (-x1 - cxp) / rx, (-y1 - cyp) / ry
    theta = _angle(1, 0, ux, uy)
    dtheta = _angle(ux, uy, vx, vy)
    if not sweep and dtheta > 0:
        dtheta -= 2 * math.pi
    elif sweep and dtheta < 0:
        dtheta += 2 * math.pi
    curves = ellipse_arc_cubics(cx, cy, rx, ry, phi, theta, dtheta)
    # концы — ровно как в файле, без ошибки округления тригонометрии
    curves[0] = (p0, *curves[0][1:])
    curves[-1] = (*curves[-1][:3], p1)
    return curves


_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_TOKEN = re.compile(rf"[A-Za-z]|{_NUM}")


def parse_path(d: str) -> list[tuple[str, tuple[Point, ...]]]:
    """`d` из команд M, L, A (абсолютных) → сегменты `("line" | "cubic", точки)`."""
    tokens = _TOKEN.findall(d)
    segs: list[tuple[str, tuple[Point, ...]]] = []
    pos: Point | None = None
    i, cmd = 0, None
    while i < len(tokens):
        if tokens[i].isalpha():
            cmd = tokens[i]
            i += 1
            continue
        if cmd == "M":
            pos = (float(tokens[i]), float(tokens[i + 1]))
            i += 2
            cmd = "L"  # по SVG пары чисел после M — это L
        elif cmd == "L":
            nxt = (float(tokens[i]), float(tokens[i + 1]))
            segs.append(("line", (pos, nxt)))
            pos, i = nxt, i + 2
        elif cmd == "A":
            rx, ry, rot, large, sweep, x, y = (float(t) for t in tokens[i:i + 7])
            nxt = (x, y)
            curves = svg_arc_cubics(pos, rx, ry, rot, bool(large), bool(sweep), nxt)
            if curves is None:
                segs.append(("line", (pos, nxt)))
            segs.extend(("cubic", c) for c in curves or [])
            pos, i = nxt, i + 7
        else:
            raise ValueError(f"команда пути {cmd!r} не поддерживается: {d[:80]}")
    return segs


_ROTATE = re.compile(rf"rotate\(\s*({_NUM})(?:[\s,]+({_NUM})[\s,]+({_NUM}))?\s*\)")


def parse_rotate(transform: str | None) -> tuple[float, float, float]:
    """`rotate(a[, x, y])` → (угол в градусах, центр); другие преобразования — ошибка."""
    if not transform:
        return 0.0, 0.0, 0.0
    m = _ROTATE.fullmatch(transform.strip())
    if not m:
        raise ValueError(f"преобразование не поддерживается: {transform}")
    return float(m[1]), float(m[2] or 0), float(m[3] or 0)


def rotate_points(points: tuple[Point, ...], a: float, cx: float, cy: float
                  ) -> tuple[Point, ...]:
    if not a:
        return points
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return tuple((cx + (x - cx) * c - (y - cy) * s, cy + (x - cx) * s + (y - cy) * c)
                 for x, y in points)


def _rgb(value: str | None) -> list[float] | None:
    if not value or value == "none":
        return None
    nums = re.findall(r"\d+", value)
    return [round(int(n) / 255, 4) for n in nums[:3]]


# Средняя ширина знака в долях кегля: точной метрики шрифта у нас нет, рамка текста приблизительна.
TEXT_ADVANCE = 0.6


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_sheet(path: Path | str) -> Sheet:
    """Прочитать лист FloorPlanCAD: все примитивы с исходной разметкой."""
    path = Path(path)
    name = path.stem
    root = ET.parse(path).getroot()
    _, _, width, height = (float(v) for v in root.get("viewBox", "0 0 100 100").split())
    prims: list[Primitive] = []
    seq = 0

    def elements():
        for child in root:
            if child.tag == SVG_NS + "g":
                lay = child.get(INKSCAPE_LABEL, child.get("id"))
                for el in child:
                    yield lay, el
            else:
                yield None, child

    for lay, el in elements():
        tag = el.tag.removeprefix(SVG_NS)
        if tag not in ("path", "circle", "ellipse", "text"):
            continue
        sem = el.get("semantic-id")
        inst = el.get("instance-id")
        sem_i = int(sem) if sem is not None else None
        inst_i = int(inst) if inst is not None else None
        a, rcx, rcy = parse_rotate(el.get("transform"))
        if tag == "text":
            prims.append(_text_primitive(el, f"{name}/t/{seq}/0", lay, seq, a, rcx, rcy))
            seq += 1
            continue
        style = {"type": "s", "stroke": _rgb(el.get("stroke")), "fill": _rgb(el.get("fill")),
                 "width": float(el.get("stroke-width", 0)), "dashes": None}
        if tag == "path":
            segs = parse_path(el.get("d", ""))
        else:
            cx, cy = float(el.get("cx")), float(el.get("cy"))
            if tag == "circle":
                rx = ry = float(el.get("r"))
            else:
                rx, ry = float(el.get("rx")), float(el.get("ry"))
            segs = [("cubic", c) for c in ellipse_arc_cubics(cx, cy, rx, ry, 0, 0, 2 * math.pi)]
        for item, (kind, pts) in enumerate(segs):
            pts = rotate_points(pts, a, rcx, rcy)
            prims.append(Primitive(f"{name}/{seq}/{item}", kind, pts, bbox_of(pts, kind == "cubic"),
                                   style, lay, seq, None, sem_i, inst_i))
        seq += 1
    return Sheet(name, path.name, file_sha256(path), width, height, prims)


def _text_primitive(el: ET.Element, pid: str, lay: str | None, seq: int, a: float, rcx: float,
                    rcy: float) -> Primitive:
    """Текст: точка привязки и приблизительная рамка (кегль × длина строки), с поворотом."""
    text = (el.text or "").strip()
    x, y = float(el.get("x", 0)), float(el.get("y", 0))
    size = float(el.get("font-size", 0))
    w = TEXT_ADVANCE * size * max(len(text), 1)
    corners = rotate_points(((x, y - size), (x + w, y - size), (x + w, y), (x, y)), a, rcx, rcy)
    rad = math.radians(a)
    style = {"font": el.get("font-family"), "size": size, "color": _rgb(el.get("fill")),
             "dir": [round(math.cos(rad), 6), round(math.sin(rad), 6)]}
    return Primitive(pid, "text", rotate_points(((x, y),), a, rcx, rcy), bbox_of(corners, False),
                     style, lay, seq, text)


# ---------------------------------------------------------------------------------------------
# Экземпляры, образцы, выходные форматы


@dataclass(slots=True)
class Instance:
    """Экземпляр «штучного» класса: его примитивы и общая рамка."""

    instance: int
    cls: FpClass
    primitives: list[str]
    bbox: Box


def _union(boxes: list[Box]) -> Box:
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)
    return x0, y0, x1 - x0, y1 - y0


def _is_object(p: Primitive) -> bool:
    return p.semantic is not None and CLASSES[p.semantic].thing and (p.instance or 0) >= 0


def instances(sheet: Sheet) -> list[Instance]:
    """Экземпляры «штучных» классов листа, по возрастанию `instance-id`."""
    groups: dict[int, list[Primitive]] = defaultdict(list)
    for p in sheet.primitives:
        if _is_object(p):
            groups[p.instance].append(p)
    out = []
    for inst in sorted(groups):
        ps = groups[inst]
        classes = {p.semantic for p in ps}
        if len(classes) != 1:
            raise ValueError(f"{sheet.sheet}: у экземпляра {inst} несколько классов {classes}")
        out.append(Instance(inst, CLASSES[ps[0].semantic], [p.id for p in ps],
                            _union([p.bbox for p in ps])))
    return out


def stuff(sheet: Sheet) -> dict[str, list[str]]:
    """Фоновые классы (стены, ограждения, …): имя класса → id примитивов."""
    out: dict[str, list[str]] = defaultdict(list)
    for p in sheet.primitives:
        if p.semantic is not None and not _is_object(p):
            out[CLASSES[p.semantic].name].append(p.id)
    return dict(out)


def choose_exemplars(objs: list[Instance]) -> dict[str, Instance]:
    """Образец класса — верхний (затем левый) экземпляр; только если экземпляров два и больше."""
    by_class: dict[str, list[Instance]] = defaultdict(list)
    for o in objs:
        by_class[o.cls.name].append(o)
    return {name: min(group, key=lambda o: (o.bbox[1], o.bbox[0], o.instance))
            for name, group in by_class.items() if len(group) >= 2}


def _r(box: Box) -> list[float]:
    return [round(v, 6) for v in box]


def ground_truth_entries(sheet: Sheet) -> list[dict]:
    """Записи листа в формате `samples/ground_truth.json`; `legend: true` — у выбранного образца."""
    objs = instances(sheet)
    chosen = {id(o) for o in choose_exemplars(objs).values()}
    return [{"symbol": o.cls.slug, "bbox": _r(o.bbox), "angle": None, "legend": id(o) in chosen}
            for o in objs]


def primitive_labels(sheet: Sheet) -> dict:
    """Разметка примитивов листа (формат `PLAN.md`, раздел 3) с образцами и фоном."""
    objs = instances(sheet)
    exemplars = choose_exemplars(objs)
    chosen = {id(o) for o in exemplars.values()}
    templates = {
        str(o.cls.std_id): {"class": o.cls.name, "instance": o.instance,
                            "primitives": o.primitives, "bbox": dict(zip("xywh", _r(o.bbox)))}
        for o in exemplars.values()
    }
    objects = [
        {"instance": o.instance, "class": o.cls.name,
         "legend_id": str(o.cls.std_id) if o.cls.name in exemplars else None,
         "primitives": o.primitives, "bbox": dict(zip("xywh", _r(o.bbox))), "status": "gt"}
        for o in objs if id(o) not in chosen
    ]
    return {"sheet": sheet.sheet, "source": sheet.source, "sha256": sheet.sha256, "units": "svg",
            "width": sheet.width, "height": sheet.height,
            "classes": "стандартные номера FloorPlanCAD (CADTransformer AnnoList)",
            "templates": templates, "objects": objects, "stuff": stuff(sheet)}


def save_primitives(sheet: Sheet, path: Path | str) -> None:
    """Примитивы листа в JSON того же вида, что `extract.save_page` (читает `extract.load_page`)."""
    data = {"sheet": sheet.sheet, "source": sheet.source, "sha256": sheet.sha256, "pymupdf": None,
            "units": "svg", "width": sheet.width, "height": sheet.height, "rotation": 0,
            "primitives": [p.to_dict() for p in sheet.primitives]}
    _write_json(path, data, compact=True)


def _write_json(path: Path | str, data: dict, compact: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (json.dumps(data, ensure_ascii=False, separators=(",", ":")) if compact
            else json.dumps(data, ensure_ascii=False, indent=1))
    path.write_text(text, encoding="utf-8")


def find_svgs(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        out += sorted(p.rglob("*.svg")) if p.is_dir() else [p]
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("paths", nargs="+", type=Path, help="SVG FloorPlanCAD или папки с ними")
    parser.add_argument("--out", type=Path, required=True, help="куда писать результат")
    parser.add_argument("--limit", type=int, default=0, help="взять только первые N листов")
    args = parser.parse_args(argv)

    files = find_svgs(args.paths)
    if args.limit:
        files = files[:args.limit]
    t0 = time.perf_counter()
    gt_files: dict[str, dict] = {}
    n_prims = n_inst = n_templates = 0
    per_class: Counter[str] = Counter()
    for f in files:
        sheet = parse_sheet(f)
        save_primitives(sheet, args.out / "sheets" / f"{sheet.sheet}.json")
        labels = primitive_labels(sheet)
        _write_json(args.out / "labels" / f"{sheet.sheet}.json", labels)
        entries = ground_truth_entries(sheet)
        gt_files[f.name] = {"units": "единицы viewBox (лист 100×100)", "pages": {"1": entries}}
        n_prims += len(sheet.primitives)
        n_inst += len(entries)
        n_templates += len(labels["templates"])
        per_class.update(e["symbol"] for e in entries)
    gt = {
        "description": "FloorPlanCAD → ground_truth. bbox = [x, y, w, h], ось Y вниз; "
                       "legend — экземпляр, выбранный образцом; angle в наборе не размечен.",
        "source": "https://floorplancad.github.io (CC BY-NC 4.0)",
        "symbols": {c.slug: c.name for c in sorted(CLASSES.values(), key=lambda c: c.std_id)
                    if c.thing},
        "files": gt_files,
    }
    _write_json(args.out / "ground_truth.json", gt)
    dt = time.perf_counter() - t0
    print(f"листов {len(files)}, примитивов {n_prims}, экземпляров {n_inst}, "
          f"образцов {n_templates}, {dt:.1f} с")
    for name, n in per_class.most_common():
        print(f"  {name:<16} {n}")


if __name__ == "__main__":
    main(sys.argv[1:])
