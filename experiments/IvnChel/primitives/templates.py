"""Шаг 3 плана: эталоны условных обозначений из легенды.

Эталон — примитивы листа (`extract.py`), которые целиком лежат в рамке `legend_item`
(с допуском `tol`, по умолчанию 1 pt), плюс текст, центр которого внутри рамки. Легенды чистые
(PLAN.md, п. 3), поэтому «целиком внутри» достаточно. Похожее правило — у `symspot/query/extract.py`
(ветка `research/yolo-symbol-spotting`): там кусок берут по доле длины внутри рамки.

Из выбранного выкидываем линии ячейки таблицы: прямые горизонтальные и вертикальные отрезки
(или прямоугольник) вдоль края рамки, к концам которых снаружи примыкает другая линия таблицы.
Знак-прямоугольник, плотно обведённый рамкой, при этом остаётся: к нему снаружи ничего не примыкает.

Нормировка: центр рамки выбранных примитивов → начало координат, её диагональ → 1.

Флаги для проверки глазами: `empty` (ничего не нашлось), `text_only`, `clipped` (элемент больше чем
наполовину внутри рамки, но не целиком — вероятно, рамка обрезала знак).

Запуск — эталоны всех легенд и лист миниатюр для проверки:
    python templates.py <папки с PDF/SVG ...> --out <папка>
В папке появятся `templates.json` и `thumbs.pdf` (страница на лист: растр | что извлечено).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # соседние модули и при `python -I`

from extract import PagePrimitives, Primitive, is_visible, outline, sample_points  # noqa: E402

Box = tuple[float, float, float, float]
Point = tuple[float, float]

# Сколько длины элемента должно быть внутри рамки, чтобы считать, что рамка его обрезала.
CLIPPED_INSIDE = 0.5

# Флаги-тревоги (красная рамка на миниатюре). `frame` и `text_only` — подсказки: на реальных
# легендах рамка по краю почти всегда часть знака («J1», «DC»), а знак-надпись («WP») бывает.
ALARM_FLAGS = {"empty", "clipped"}


@dataclass
class Template:
    """Эталон одного пункта легенды. `primitives` — id примитивов листа в порядке листа."""

    sheet: str
    legend_id: str
    coco_id: int | None
    box: Box  # рамка legend_item, pt видимой страницы
    primitives: list[str]
    dropped: list[str] = field(default_factory=list)  # линии ячейки таблицы
    crossing: list[str] = field(default_factory=list)  # пересекают рамку, не взяты
    center: Point = (0.0, 0.0)
    diag: float = 1.0
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["box"] = dict(zip("xywh", (round(v, 3) for v in self.box)))
        data["center"] = [round(v, 4) for v in self.center]
        data["diag"] = round(self.diag, 4)
        return data


# ---------------------------------------------------------------------------------------------
# Геометрия рамок и ломаных


def _expand(box: Box, d: float) -> Box:
    return box[0] - d, box[1] - d, box[2] + 2 * d, box[3] + 2 * d


def _inside(inner: Box, outer: Box) -> bool:
    return (inner[0] >= outer[0] and inner[1] >= outer[1]
            and inner[0] + inner[2] <= outer[0] + outer[2]
            and inner[1] + inner[3] <= outer[1] + outer[3])


def _clip_length(a: Point, b: Point, box: Box) -> float:
    """Длина части отрезка `ab` внутри рамки (отсечение Лианга — Барски)."""
    x0, y0, x1, y1 = box[0], box[1], box[0] + box[2], box[1] + box[3]
    dx, dy = b[0] - a[0], b[1] - a[1]
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, a[0] - x0), (dx, x1 - a[0]), (-dy, a[1] - y0), (dy, y1 - a[1])):
        if p == 0:
            if q < 0:
                return 0.0
            continue
        t = q / p
        if p < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return 0.0
    return (t1 - t0) * math.hypot(dx, dy)


def inside_fraction(prim: Primitive, box: Box) -> float:
    """Доля длины примитива внутри рамки (для текста — доля площади его рамки)."""
    if prim.kind == "text":
        x, y, w, h = prim.bbox
        ix = max(0.0, min(x + w, box[0] + box[2]) - max(x, box[0]))
        iy = max(0.0, min(y + h, box[1] + box[3]) - max(y, box[1]))
        return ix * iy / (w * h) if w * h > 0 else 0.0
    poly = outline(prim)
    total = sum(math.dist(a, b) for a, b in zip(poly, poly[1:]))
    if total == 0:
        return 1.0 if _inside(prim.bbox, box) else 0.0
    return sum(_clip_length(a, b, box) for a, b in zip(poly, poly[1:])) / total


def _point_segment(p: Point, a: Point, b: Point) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = dx * dx + dy * dy
    t = 0.0 if n == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / n))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def _distance(p: Point, prim: Primitive) -> float:
    poly = outline(prim)
    if len(poly) == 1:
        return math.dist(p, poly[0])
    return min(_point_segment(p, a, b) for a, b in zip(poly, poly[1:]))


# ---------------------------------------------------------------------------------------------
# Линии ячейки таблицы


def _along_edge(prim: Primitive, box: Box, tol: float) -> bool:
    """Прямой отрезок вдоль края рамки длиной не меньше половины этой стороны; или прямоугольник,
    совпадающий с рамкой."""
    x0, y0, x1, y1 = box[0], box[1], box[0] + box[2], box[1] + box[3]
    if prim.kind == "rect":
        bx, by, bw, bh = prim.bbox
        return (abs(bx - x0) <= tol and abs(by - y0) <= tol
                and abs(bx + bw - x1) <= tol and abs(by + bh - y1) <= tol)
    if prim.kind != "line":
        return False
    (ax, ay), (bx, by) = prim.points
    if abs(ay - by) <= tol / 2:  # горизонталь
        y = (ay + by) / 2
        return (abs(y - y0) <= tol or abs(y - y1) <= tol) and abs(ax - bx) >= 0.5 * box[2]
    if abs(ax - bx) <= tol / 2:  # вертикаль
        x = (ax + bx) / 2
        return (abs(x - x0) <= tol or abs(x - x1) <= tol) and abs(ay - by) >= 0.5 * box[3]
    return False


def _as_rect(prim: Primitive) -> Primitive:
    """Четырёхугольник `qu` для проверки «рамка по краю» считаем прямоугольником по его bbox."""
    if prim.kind == "rect":
        return prim
    return Primitive(prim.id, "rect", prim.points, prim.bbox, prim.style, prim.layer, prim.seqno,
                     prim.path, prim.item)


def _cell_lines(chosen: list[Primitive], others: list[Primitive], box: Box,
                tol: float) -> list[Primitive]:
    """Какие из выбранных элементов — линии ячейки таблицы.

    Линия ячейки идёт вдоль края рамки, и к одному из её концов (углов) примыкает элемент, который
    в эталон не попал: соседняя ячейка, продолжение сетки. Повторяем, пока список растёт: так
    находится и сторона, которая касается таблицы только через уже найденные линии ячейки.
    """
    outside = [p for p in others if p.kind != "text"]
    edges = [p for p in chosen if _along_edge(p, box, 2 * tol)]
    found: list[Primitive] = []
    changed = True
    while changed:
        changed = False
        for prim in edges:
            if prim in found:
                continue
            ends = prim.points if prim.kind == "rect" else (prim.points[0], prim.points[-1])
            if any(_distance(e, o) <= tol for e in ends for o in outside + found if o is not prim):
                found.append(prim)
                changed = True
    return found


# ---------------------------------------------------------------------------------------------
# Эталон


def extract_template(page: PagePrimitives, box: Box, legend_id: str,
                     coco_id: int | None = None, tol: float = 1.0) -> Template:
    """Эталон из рамки `box` (pt видимой страницы)."""
    padded = _expand(box, tol)
    candidates = [p for p in page.query(padded) if is_visible(p)]
    chosen: list[Primitive] = []
    others: list[Primitive] = []
    for prim in candidates:
        if prim.kind == "text":
            x, y, w, h = prim.bbox
            center_in = _inside((x + w / 2, y + h / 2, 0, 0), box)
            ok = center_in and inside_fraction(prim, padded) >= 0.5
        else:
            ok = _inside(prim.bbox, padded)
        (chosen if ok else others).append(prim)

    dropped = _cell_lines(chosen, others, box, tol)
    chosen = [p for p in chosen if p not in dropped]
    crossing = [p for p in others if inside_fraction(p, box) > 0]

    flags = []
    if not chosen:
        flags.append("empty")
    elif all(p.kind == "text" for p in chosen):
        flags.append("text_only")
    if any(p.kind != "text" and inside_fraction(p, box) >= CLIPPED_INSIDE for p in crossing):
        flags.append("clipped")
    if any(p.kind in ("rect", "quad") and _along_edge(_as_rect(p), box, 2 * tol) for p in chosen):
        flags.append("frame")  # рамка по краю: часть знака или ячейка таблицы — решает человек

    if chosen:
        x0 = min(p.bbox[0] for p in chosen)
        y0 = min(p.bbox[1] for p in chosen)
        x1 = max(p.bbox[0] + p.bbox[2] for p in chosen)
        y1 = max(p.bbox[1] + p.bbox[3] for p in chosen)
    else:
        x0, y0, x1, y1 = box[0], box[1], box[0] + box[2], box[1] + box[3]
    center = ((x0 + x1) / 2, (y0 + y1) / 2)
    diag = math.hypot(x1 - x0, y1 - y0) or 1.0
    return Template(page.sheet, str(legend_id), coco_id, tuple(box), [p.id for p in chosen],
                    [p.id for p in dropped], [p.id for p in crossing], center, diag, flags)


def normalized(template: Template, page: PagePrimitives, step: float = 0.01) -> dict:
    """Точки примитивов эталона в нормированных координатах: id → [(x, y), ...].

    `step` — шаг в нормированных единицах (доля диагонали), по умолчанию 1 % диагонали.
    """
    prims = page.by_id()
    cx, cy = template.center
    k = template.diag
    return {pid: [((x - cx) / k, (y - cy) / k) for x, y in sample_points(prims[pid], step * k)]
            for pid in template.primitives}


def legend_sheet_for(sheet: str, legend_sheets: list[str]) -> str:
    """Лист с легендой для листа `sheet`.

    У SVG легенда семейства вынесена в отдельный лист: `01_worcester_FA-101_…` →
    `worcester_FAN-001_legend` (по префиксу `worcester_`, `usc_`, `canada_`, `wisd_`, `va_`).
    Для PDF легенда на том же листе.
    """
    if sheet in legend_sheets:
        return sheet
    tokens = sheet.split("_")[:2]
    for legend in legend_sheets:
        if legend.split("_")[0] in tokens:
            return legend
    return sheet


def _legend_order(legend_id: str) -> tuple:
    return (0, int(legend_id), "") if legend_id.isdigit() else (1, 0, legend_id)


# ---------------------------------------------------------------------------------------------
# Лист миниатюр


def _font(size: int):
    from PIL import ImageFont

    for path in ("/System/Library/Fonts/Supplemental/Arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def render_thumb(doc_page, page: PagePrimitives, template: Template, size: int = 150):
    """Миниатюра: слева растр вокруг рамки (рамка синяя), справа — что извлечено.

    Справа: чёрное — эталон, зелёная рамка — текст эталона, красное — выкинутые линии таблицы,
    оранжевое — элементы, пересекающие рамку (не взяты).
    """
    import pymupdf
    from PIL import Image, ImageDraw

    x, y, w, h = template.box
    side = max(w, h) * 1.4 + 4
    cx, cy = x + w / 2, y + h / 2
    region = (cx - side / 2, cy - side / 2, side, side)
    zoom = size / side
    clip = pymupdf.Rect(region[0], region[1], region[0] + side, region[1] + side)
    pix = doc_page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip, alpha=False)
    raster = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    left = Image.new("RGB", (size, size), "white")
    left.paste(raster, (0, 0))

    def to_px(p: Point) -> Point:
        return (p[0] - region[0]) * zoom, (p[1] - region[1]) * zoom

    box_px = [to_px((x, y)), to_px((x + w, y + h))]
    ImageDraw.Draw(left).rectangle(box_px, outline=(40, 90, 230), width=1)

    right = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(right)
    draw.rectangle(box_px, outline=(200, 210, 240), width=1)
    prims = page.by_id()
    layers = [(template.crossing, (245, 160, 40)), (template.dropped, (220, 30, 30)),
              (template.primitives, (0, 0, 0))]
    for ids, color in layers:
        for pid in ids:
            prim = prims[pid]
            if prim.kind == "text":
                color_t = (0, 150, 60) if color == (0, 0, 0) else color
                draw.polygon([to_px(p) for p in prim.points], outline=color_t)
                continue
            draw.line([to_px(p) for p in outline(prim, 0.2 / zoom)], fill=color, width=1)
    return left, right


def contact_sheet(doc_page, page: PagePrimitives, templates: list[Template], title: str,
                  columns: int = 6, size: int = 150):
    """Одна картинка со всеми эталонами листа."""
    from PIL import Image, ImageDraw

    cell_w, cell_h = 2 * size + 12, size + 34
    rows = max(1, math.ceil(len(templates) / columns))
    sheet = Image.new("RGB", (columns * cell_w + 10, rows * cell_h + 50), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 10), title, fill="black", font=_font(20))
    small = _font(12)
    prims = page.by_id()
    for k, t in enumerate(templates):
        ox, oy = 10 + (k % columns) * cell_w, 44 + (k // columns) * cell_h
        left, right = render_thumb(doc_page, page, t, size)
        sheet.paste(left, (ox, oy))
        sheet.paste(right, (ox + size + 2, oy))
        texts = " ".join(prims[i].text for i in t.primitives if prims[i].kind == "text")
        label = f"#{t.legend_id}  {len(t.primitives)} эл."
        if t.dropped:
            label += f"  −{len(t.dropped)} таб."
        if texts:
            label += f"  «{texts[:14]}»"
        bad = bool(set(t.flags) & ALARM_FLAGS)
        draw.text((ox, oy + size + 2), label, fill="black", font=small)
        if t.flags:
            draw.text((ox, oy + size + 16), " ".join(t.flags),
                      fill=(210, 0, 0) if bad else (130, 130, 130), font=small)
        draw.rectangle([ox - 2, oy - 2, ox + 2 * size + 4, oy + size + 30],
                       outline=(210, 0, 0) if bad else (220, 220, 220), width=2 if bad else 1)
    return sheet


def main(argv: list[str] | None = None) -> None:
    from coords import ANNOTATIONS, find_source, load_coco_boxes, page_boxes
    from extract import extract_page, open_document

    import pymupdf

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("roots", nargs="+", type=Path, help="папки с исходными PDF/SVG")
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tol", type=float, default=1.0)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    sheets = load_coco_boxes(sorted(args.annotations.glob("*.json")))
    result, pages, stats = {}, [], []
    for key, sheet in sorted(sheets.items()):
        if not any(a.category == "legend_item" for a in sheet.annotations):
            continue
        source = find_source(key, args.roots)
        if source is None:
            print(f"{key}: нет файла чертежа")
            continue
        page = extract_page(source, sheet=key)
        doc = open_document(source)
        frame = __import__("coords").PageFrame.from_page(doc[0], sheet.image_w, sheet.image_h)
        boxes = [b for b in page_boxes(frame, sheet) if b.category == "legend_item"]
        templates = [extract_template(page, b.bbox, b.legend_id or "?", b.coco_id, args.tol)
                     for b in boxes]
        templates.sort(key=lambda t: _legend_order(t.legend_id))
        flagged = [t for t in templates if t.flags]
        stats.append((key, len(templates), len(flagged)))
        print(f"{key:30s} эталонов {len(templates):3d}  с флагами {len(flagged):3d}  "
              f"выкинуто линий таблицы {sum(len(t.dropped) for t in templates)}", flush=True)
        result[key] = {"source": source.name, "sha256": page.sha256, "pymupdf": page.pymupdf,
                       "units": "pt", "templates": [t.to_dict() for t in templates]}
        title = (f"{key}: {len(templates)} эталонов, с флагами {len(flagged)}.  Слева растр "
                 f"(синяя рамка CVAT), справа извлечено: чёрное — эталон, зелёное — текст, "
                 f"красное — линии таблицы, оранжевое — пересекают рамку")
        pages.append(contact_sheet(doc[0], page, templates, title))
        doc.close()
    (args.out / "templates.json").write_text(json.dumps(result, ensure_ascii=False, indent=1),
                                             encoding="utf-8")
    if pages:
        pages[0].save(args.out / "thumbs.pdf", save_all=True, append_images=pages[1:],
                      resolution=110)
    total = sum(n for _, n, _ in stats)
    print(f"Итого эталонов: {total}, с флагами: {sum(f for _, _, f in stats)}; "
          f"{args.out / 'thumbs.pdf'}")
    del pymupdf


if __name__ == "__main__":
    sys.exit(main())
