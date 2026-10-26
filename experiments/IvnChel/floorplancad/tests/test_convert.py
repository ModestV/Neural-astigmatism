"""Тесты конвертера FloorPlanCAD → наши форматы (примитивы, разметка примитивов, ground_truth).

SVG в тестах повторяют формат исходных файлов набора: слой — `<g inkscape:label=…>`, каждый `path` —
один отрезок `M…L` или одна дуга `M…A`, окружности и эллипсы отдельными тегами, поворот —
только `rotate(a, x, y)`, класс и экземпляр — атрибуты `semantic-id` и `instance-id`.
"""

import json
import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "primitives"))

import convert  # noqa: E402

HEAD = ('<?xml version="1.0" encoding="utf-8"?>\n'
        '<svg version="1.1" viewBox="0 0 100.0 100.0" xmlns="http://www.w3.org/2000/svg" '
        'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape">\n')
STYLE = 'fill="none" stroke="rgb(0,178,0)" stroke-width="0.1"'


def layer(name: str, body: str) -> str:
    return f'<g id="layer{name}" inkscape:groupmode="layer" inkscape:label="{name}">\n{body}</g>\n'


def lab(sem: int, inst: int) -> str:
    return f'semantic-id="{sem}" instance-id="{inst}"'


def write(tmp_path: Path, body: str, name: str = "0001-0002.svg") -> Path:
    path = tmp_path / name
    path.write_text(HEAD + body + "</svg>\n", encoding="utf-8")
    return path


def door(x: float, y: float, inst: int) -> str:
    """Одиночная дверь (исходный класс 3): полотно-отрезок и четверть окружности радиуса 5."""
    return (f'<path d="M {x},{y} L {x},{y - 5}" {STYLE} {lab(3, inst)}/>\n'
            f'<path d="M {x},{y - 5} A 5,5 0.0 0,1 {x + 5},{y}" {STYLE} {lab(3, inst)}/>\n')


SHEET = (
    layer("WALL", f'<path d="M 0,90 L 100,90" {STYLE} {lab(1, -1)}/>\n'
                  f'<path d="M 0,92 L 100,92" {STYLE} {lab(1, -1)}/>\n')
    + layer("A-DOOR", door(10, 50, 7) + door(60, 20, 8))
    + layer("LVTRY", f'<circle cx="80" cy="70" r="3" {STYLE} {lab(23, 9)}/>\n')
    + layer("PUB_DIM", f'<path d="M 0,99 L 20,99" {STYLE}/>\n'
                       '<text fill="rgb(160,53,53)" font-family="Noto Sans CJK SC" font-size="2" '
                       'transform="rotate(-0.0,30,40)" x="30" y="40">\n   FM\n  </text>\n')
)


def approx_box(box, expected, tol=1e-6):
    return all(abs(a - b) <= tol for a, b in zip(box, expected))


def on_circle(points, cx, cy, r, rel=3e-4):
    """Кривая Безье на 90° отходит от окружности не больше чем на 2,7e-4 радиуса."""
    return all(abs(math.hypot(x - cx, y - cy) - r) <= rel * r for x, y in points)


# ---------------------------------------------------------------------------------------------
# Таблица классов


def test_class_table_covers_all_raw_ids():
    assert sorted(convert.CLASSES) == list(range(1, 36))
    assert sorted(c.std_id for c in convert.CLASSES.values()) == list(range(1, 36))


@pytest.mark.parametrize("raw,name,thing", [
    (3, "single door", True), (9, "window", True), (21, "airconditioner", True),
    (22, "gas stove", True), (23, "sink", True), (30, "stairs", True), (31, "elevator", True),
    (1, "wall", False), (2, "curtain wall", False), (33, "railing", False),
    (34, "row chairs", False), (35, "parking spot", False),
])
def test_class_table_matches_layers_seen_in_data(raw, name, thing):
    cls = convert.CLASSES[raw]
    assert cls.name == name
    assert cls.thing is thing


# ---------------------------------------------------------------------------------------------
# Примитивы


def test_line_primitive(tmp_path):
    sheet = convert.parse_sheet(write(tmp_path, SHEET))
    wall = sheet.primitives[0]
    assert wall.id == "0001-0002/0/0"
    assert wall.kind == "line"
    assert wall.points == ((0.0, 90.0), (100.0, 90.0))
    assert approx_box(wall.bbox, (0, 90, 100, 0))
    assert wall.layer == "WALL"
    assert wall.seqno == 0
    assert wall.style["width"] == 0.1
    assert wall.style["stroke"] == pytest.approx([0, 178 / 255, 0], abs=1e-4)  # округлено


def test_sheet_size_from_viewbox(tmp_path):
    sheet = convert.parse_sheet(write(tmp_path, SHEET))
    assert (sheet.width, sheet.height) == (100.0, 100.0)
    assert sheet.sheet == "0001-0002"


def test_quarter_arc_becomes_cubic_on_circle(tmp_path):
    sheet = convert.parse_sheet(write(tmp_path, layer("A", door(10, 50, 1))))
    arc = [p for p in sheet.primitives if p.seqno == 1]
    assert all(p.kind == "cubic" for p in arc)
    assert arc[0].points[0] == pytest.approx((10, 45))
    assert arc[-1].points[-1] == pytest.approx((15, 50))
    sampled = [convert.cubic_at(p.points, t) for p in arc for t in (0.25, 0.5, 0.75)]
    assert on_circle(sampled, 10, 50, 5)
    # от (10, 45) до (15, 50) по часовой стрелке (sweep=1, ось Y вниз): правый верхний квадрант
    x0 = min(p.bbox[0] for p in arc)
    x1 = max(p.bbox[0] + p.bbox[2] for p in arc)
    y0 = min(p.bbox[1] for p in arc)
    y1 = max(p.bbox[1] + p.bbox[3] for p in arc)
    assert (x0, y0, x1, y1) == pytest.approx((10, 45, 15, 50), abs=1e-6)


def test_arc_ids_share_element_number(tmp_path):
    sheet = convert.parse_sheet(write(tmp_path, layer("A", door(10, 50, 1))))
    assert [p.id for p in sheet.primitives][:2] == ["0001-0002/0/0", "0001-0002/1/0"]


def test_large_arc_is_split_and_stays_on_circle(tmp_path):
    body = layer("A", f'<path d="M 50,40 A 10,10 0.0 1,1 40,50" {STYLE}/>\n')  # три четверти
    prims = convert.parse_sheet(write(tmp_path, body)).primitives
    assert len(prims) >= 3
    sampled = [convert.cubic_at(p.points, t) for p in prims for t in (0.0, 0.3, 0.6, 1.0)]
    assert on_circle(sampled, 50, 50, 10)
    assert prims[-1].points[-1] == pytest.approx((40, 50))


def test_elliptic_rotated_arc_endpoints(tmp_path):
    body = layer("A", f'<path d="M 30,20 A 8,4 30.0 0,1 20,28" {STYLE}/>\n')
    prims = convert.parse_sheet(write(tmp_path, body)).primitives
    assert prims[0].points[0] == pytest.approx((30, 20))
    assert prims[-1].points[-1] == pytest.approx((20, 28))


def test_circle_is_four_cubics(tmp_path):
    sheet = convert.parse_sheet(write(tmp_path, SHEET))
    circle = [p for p in sheet.primitives if p.layer == "LVTRY"]
    assert len(circle) == 4 and all(p.kind == "cubic" for p in circle)
    assert len({p.id.rsplit("/", 1)[0] for p in circle}) == 1
    sampled = [convert.cubic_at(p.points, t) for p in circle for t in (0.2, 0.5, 0.8)]
    assert on_circle(sampled, 80, 70, 3)


def test_rotated_ellipse_bbox(tmp_path):
    body = layer("A", f'<ellipse cx="50" cy="50" rx="4" ry="2" {STYLE} '
                      'transform="rotate(90.0,50,50)"/>\n')
    prims = convert.parse_sheet(write(tmp_path, body)).primitives
    x0 = min(p.bbox[0] for p in prims)
    x1 = max(p.bbox[0] + p.bbox[2] for p in prims)
    y0 = min(p.bbox[1] for p in prims)
    y1 = max(p.bbox[1] + p.bbox[3] for p in prims)
    assert (x0, y0, x1, y1) == pytest.approx((48, 46, 52, 54), abs=1e-3)


def test_text_primitive(tmp_path):
    sheet = convert.parse_sheet(write(tmp_path, SHEET))
    (text,) = [p for p in sheet.primitives if p.kind == "text"]
    assert text.text == "FM"
    assert text.id.startswith("0001-0002/t/")
    x, y, w, h = text.bbox
    assert x <= 30 <= x + w and y <= 40 <= y + h + 1e-9
    assert text.style["size"] == 2.0


def test_unsupported_transform_is_an_error(tmp_path):
    body = layer("A", f'<circle cx="1" cy="1" r="1" {STYLE} transform="scale(2)"/>\n')
    with pytest.raises(ValueError, match="scale"):
        convert.parse_sheet(write(tmp_path, body))


# ---------------------------------------------------------------------------------------------
# Экземпляры и образцы


def test_instances_group_primitives(tmp_path):
    sheet = convert.parse_sheet(write(tmp_path, SHEET))
    objects = {o.instance: o for o in convert.instances(sheet)}
    assert set(objects) == {7, 8, 9}
    d7 = objects[7]
    assert d7.cls.name == "single door"
    # отрезок (элемент 2) и дуга (элемент 3); дуга может дать несколько кривых
    assert {pid.split("/")[1] for pid in d7.primitives} == {"2", "3"}
    assert approx_box(d7.bbox, (10, 45, 5, 5), tol=1e-6)
    assert objects[9].cls.name == "sink"


def test_stuff_is_kept_apart_from_objects(tmp_path):
    sheet = convert.parse_sheet(write(tmp_path, SHEET))
    stuff = convert.stuff(sheet)
    assert set(stuff) == {"wall"}
    assert stuff["wall"] == ["0001-0002/0/0", "0001-0002/1/0"]


def test_unlabeled_primitives_belong_to_nothing(tmp_path):
    sheet = convert.parse_sheet(write(tmp_path, SHEET))
    used = {pid for o in convert.instances(sheet) for pid in o.primitives}
    used |= {pid for ids in convert.stuff(sheet).values() for pid in ids}
    dim = [p.id for p in sheet.primitives if p.layer == "PUB_DIM"]
    assert dim and not used & set(dim)


def test_exemplar_only_for_classes_with_two_or_more_instances(tmp_path):
    sheet = convert.parse_sheet(write(tmp_path, SHEET))
    exemplars = convert.choose_exemplars(convert.instances(sheet))
    assert set(exemplars) == {"single door"}
    assert exemplars["single door"].instance == 8  # верхняя из двух дверей (меньший y)


def test_exemplar_choice_is_deterministic(tmp_path):
    sheet = convert.parse_sheet(write(tmp_path, SHEET))
    objs = convert.instances(sheet)
    a = convert.choose_exemplars(objs)
    b = convert.choose_exemplars(list(reversed(objs)))
    assert a["single door"].instance == b["single door"].instance


# ---------------------------------------------------------------------------------------------
# Выходные форматы


def test_ground_truth_entries(tmp_path):
    sheet = convert.parse_sheet(write(tmp_path, SHEET))
    entries = convert.ground_truth_entries(sheet)
    doors = [e for e in entries if e["symbol"] == "single_door"]
    assert len(doors) == 2
    assert sum(e["legend"] for e in doors) == 1
    assert all(e["angle"] is None for e in entries)
    sink = next(e for e in entries if e["symbol"] == "sink")
    assert sink["bbox"] == pytest.approx([77, 67, 6, 6], abs=1e-6)
    assert sink["legend"] is False


def test_primitive_labels_format(tmp_path):
    sheet = convert.parse_sheet(write(tmp_path, SHEET))
    labels = convert.primitive_labels(sheet)
    assert labels["sheet"] == "0001-0002"
    assert labels["units"] == "svg"
    assert len(labels["sha256"]) == 64
    assert set(labels["templates"]) == {"1"}  # стандартный номер класса single door
    tpl = labels["templates"]["1"]
    assert tpl["class"] == "single door" and tpl["instance"] == 8
    objs = {o["instance"]: o for o in labels["objects"]}
    assert objs[7]["legend_id"] == "1" and objs[7]["status"] == "gt"
    assert objs[9]["legend_id"] is None  # раковина одна — образца нет
    assert labels["stuff"]["wall"] == ["0001-0002/0/0", "0001-0002/1/0"]


def test_saved_primitives_load_with_extract(tmp_path):
    extract = pytest.importorskip("extract")
    sheet = convert.parse_sheet(write(tmp_path, SHEET))
    out = tmp_path / "sheet.json"
    convert.save_primitives(sheet, out)
    page = extract.load_page(out)
    assert len(page.primitives) == len(sheet.primitives)
    first = page.primitives[0]
    assert first.id == "0001-0002/0/0" and first.kind == "line" and first.layer == "WALL"
    found = page.query((9, 44, 7, 7))
    assert {p.id.split("/")[1] for p in found} >= {"2", "3"}


def test_cli_writes_all_outputs(tmp_path):
    src = tmp_path / "svg"
    src.mkdir()
    write(src, SHEET, "0001-0002.svg")
    write(src, layer("A", door(10, 50, 1)), "0001-0003.svg")
    out = tmp_path / "out"
    convert.main([str(src), "--out", str(out)])
    assert sorted(p.name for p in (out / "sheets").iterdir()) == ["0001-0002.json",
                                                                   "0001-0003.json"]
    assert (out / "labels" / "0001-0002.json").exists()
    gt = json.loads((out / "ground_truth.json").read_text(encoding="utf-8"))
    assert set(gt["files"]) == {"0001-0002.svg", "0001-0003.svg"}
    assert gt["symbols"]["single_door"] == "single door"
    assert gt["files"]["0001-0002.svg"]["pages"]["1"]
