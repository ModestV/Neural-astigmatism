"""Тесты извлечения примитивов (шаг 1 плана) на синтетических PDF и SVG."""

import json
import math
import random
import sys
from pathlib import Path

import pymupdf
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract import (  # noqa: E402
    GridIndex, extract_page, is_visible, load_page, main, sample_points, save_page)
from synth import basic_page, basic_svg  # noqa: E402


def by_path(page, path_idx):
    return [p for p in page.primitives if p.path == path_idx]


def by_text(page, text):
    found, = [p for p in page.primitives if p.kind == "text" and p.text == text]
    return found


def approx_pts(actual, expected, tol=1e-3):
    assert len(actual) == len(expected)
    for (ax, ay), (ex, ey) in zip(actual, expected):
        assert abs(ax - ex) < tol and abs(ay - ey) < tol, (actual, expected)


def test_kinds_ids_and_style(tmp_path):
    page = extract_page(basic_page(tmp_path / "a.pdf", layer="LIGHT FIX"), sheet="a")
    line, = by_path(page, 0)
    assert line.id == "a/0/0" and line.kind == "line"
    approx_pts(line.points, [(10, 20), (60, 20)])
    assert line.style["width"] == pytest.approx(1.5)
    assert line.layer == "LIGHT FIX"
    assert line.seqno == 0

    circle = by_path(page, 1)
    assert [p.kind for p in circle] == ["cubic"] * 4
    assert [p.id for p in circle] == [f"a/1/{k}" for k in range(4)]
    assert all(p.layer is None for p in circle)
    # bbox окружности считается по самой кривой, а не по контрольным точкам
    xs = [p.bbox[0] for p in circle] + [p.bbox[0] + p.bbox[2] for p in circle]
    ys = [p.bbox[1] for p in circle] + [p.bbox[1] + p.bbox[3] for p in circle]
    assert (min(xs), max(xs), min(ys), max(ys)) == pytest.approx((90, 110, 40, 60), abs=1e-3)

    rect, = by_path(page, 2)
    assert rect.kind == "rect"
    approx_pts(rect.points, [(140, 10), (170, 10), (170, 30), (140, 30)])
    assert rect.bbox == pytest.approx((140, 10, 30, 20))

    text = by_text(page, "AB")
    assert text.id == "a/t/0/0" and text.path is None  # фрагмент 0, слово 0
    assert text.bbox[0] == pytest.approx(120, abs=0.5)
    assert text.bbox[1] < 80 < text.bbox[1] + text.bbox[3]  # базовая линия внутри рамки
    assert text.style["color"] == [0, 0, 0]

    assert page.sheet == "a" and page.rotation == 0
    assert (page.width, page.height) == (200, 100)
    assert len(page.sha256) == 64 and page.pymupdf == pymupdf.VersionBind


def test_thin_filled_polygon_becomes_line(tmp_path):
    page = extract_page(basic_page(tmp_path / "a.pdf"), sheet="a")
    thin, = by_path(page, 3)  # 4 стороны залитого полигона → одна линия по оси
    assert thin.kind == "line" and thin.id == "a/3/0"
    approx_pts(thin.points, [(10, 70.2), (80, 70.2)])
    assert thin.style["fill_as_line"] is True
    assert thin.style["width"] == pytest.approx(0.4, abs=1e-3)
    white, = by_path(page, 4)  # белая полоса остаётся залитой фигурой
    assert white.kind == "rect" and "fill_as_line" not in white.style
    assert white.style["fill"] == [1, 1, 1]


def test_rotated_page_gives_visible_coordinates(tmp_path):
    """/Rotate 270: видимая точка = (y, W − x), где W = 200 — ширина неповёрнутой страницы."""
    path = basic_page(tmp_path / "r.pdf", rotate=270)
    page = extract_page(path, sheet="r")
    assert page.rotation == 270 and (page.width, page.height) == (100, 200)
    line, = by_path(page, 0)
    approx_pts(line.points, [(20, 190), (20, 140)])
    rect, = by_path(page, 2)
    assert rect.bbox == pytest.approx((10, 30, 20, 30))
    text = by_text(page, "AB")
    # текст «AB» после поворота идёт снизу вверх; рамка — в видимых координатах
    assert text.bbox[0] < 80 < text.bbox[0] + text.bbox[2]
    assert text.bbox[1] + text.bbox[3] == pytest.approx(200 - 120, abs=0.5)

    # Независимая проверка: на растре повёрнутой страницы под точками примитивов есть чернила.
    # Смотрим окрестность ±1 пиксель: точка на торце линии лежит ровно на границе чернил.
    pix = pymupdf.open(path)[0].get_pixmap(dpi=72 * 4)
    for prim in by_path(page, 0) + by_path(page, 1) + by_path(page, 2):
        for x, y in sample_points(prim, 2.0):
            px, py = int(x * 4), int(y * 4)
            ink = min(min(pix.pixel(min(max(px + dx, 0), pix.width - 1),
                                    min(max(py + dy, 0), pix.height - 1)))
                      for dx in (-1, 0, 1) for dy in (-1, 0, 1))
            assert ink < 160, (prim.id, x, y)


def test_text_is_split_into_words(tmp_path):
    """Знак «VP» и описание в одном фрагменте через пробелы → отдельные примитивы-слова."""
    page = extract_page(basic_page(tmp_path / "a.pdf"), sheet="a")
    vp, lamp = by_text(page, "VP"), by_text(page, "LAMP")
    assert vp.id.rsplit("/", 1)[0] == lamp.id.rsplit("/", 1)[0]  # один фрагмент
    assert (vp.id[-2:], lamp.id[-2:]) == ("/0", "/1")
    assert vp.bbox[0] == pytest.approx(120, abs=0.3)
    assert vp.bbox[0] + vp.bbox[2] < 120 + 10  # рамка «VP» не тянется на пробелы
    assert lamp.bbox[0] > vp.bbox[0] + vp.bbox[2] + 5
    assert vp.style["dir"] == lamp.style["dir"] == (1.0, 0.0)


def test_visibility(tmp_path):
    """Белая заливка (маска, фон ячейки) не видна на бумаге; чёрный штрих и текст — видны."""
    page = extract_page(basic_page(tmp_path / "a.pdf"), sheet="a")
    visible = {p.path: is_visible(p) for p in page.primitives if p.path is not None}
    assert visible == {0: True, 1: True, 2: True, 3: True, 4: False}
    assert is_visible(by_text(page, "AB"))


def test_svg_is_read_like_pdf(tmp_path):
    page = extract_page(basic_svg(tmp_path / "s.svg"), sheet="s")
    assert (page.width, page.height) == (200, 100)
    lines = [p for p in page.primitives if p.kind == "line"]
    assert len(lines) == 1
    approx_pts(lines[0].points, [(10, 20), (60, 20)])
    assert [p.text for p in page.primitives if p.kind == "text"] == ["AB"]


def test_ids_are_stable_and_unique(tmp_path):
    path = basic_page(tmp_path / "a.pdf")
    first, second = extract_page(path, sheet="a"), extract_page(path, sheet="a")
    ids = [p.id for p in first.primitives]
    assert ids == [p.id for p in second.primitives]
    assert len(ids) == len(set(ids))
    assert first.by_id()["a/0/0"].kind == "line"


def test_sample_points_spacing_and_shape(tmp_path):
    page = extract_page(basic_page(tmp_path / "a.pdf"), sheet="a")
    line, = by_path(page, 0)
    pts = sample_points(line, 0.5)
    assert pts[0] == pytest.approx((10, 20)) and pts[-1] == pytest.approx((60, 20))
    gaps = [math.dist(a, b) for a, b in zip(pts, pts[1:])]
    assert max(gaps) <= 0.5 + 1e-9
    for arc in by_path(page, 1):
        pts = sample_points(arc, 0.5)
        assert all(abs(math.dist(p, (100, 50)) - 10) < 0.05 for p in pts)
        assert max(math.dist(a, b) for a, b in zip(pts, pts[1:])) <= 0.5 + 1e-9


def test_grid_index_matches_brute_force():
    rnd = random.Random(0)
    boxes = []
    for _ in range(500):
        x, y = rnd.uniform(0, 1000), rnd.uniform(0, 500)
        w, h = rnd.choice([(rnd.uniform(0, 5), rnd.uniform(0, 5)), (rnd.uniform(0, 600), 0.0)])
        boxes.append((x, y, w, h))
    index = GridIndex(boxes, cell=20)
    for _ in range(200):
        qx, qy = rnd.uniform(-50, 1000), rnd.uniform(-50, 500)
        q = (qx, qy, rnd.uniform(0, 80), rnd.uniform(0, 80))
        expected = [i for i, (x, y, w, h) in enumerate(boxes)
                    if x <= q[0] + q[2] and q[0] <= x + w and y <= q[1] + q[3] and q[1] <= y + h]
        assert sorted(index.query(q)) == expected


def test_page_query_uses_index(tmp_path):
    page = extract_page(basic_page(tmp_path / "a.pdf"), sheet="a")
    found = {p.id for p in page.query((85, 35, 30, 30))}
    assert found == {f"a/1/{k}" for k in range(4)}


def test_save_and_load_roundtrip(tmp_path):
    """Лист → JSON → лист: те же примитивы, координаты с точностью до 1e-4 pt."""
    src = basic_page(tmp_path / "a.pdf", rotate=270, layer="LIGHT FIX")
    page = extract_page(src, sheet="a")
    out = tmp_path / "sheets" / "a.json"
    save_page(page, out)

    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["sheet"] == "a" and data["source"] == "a.pdf" and data["units"] == "pt"
    assert data["sha256"] == page.sha256 and data["pymupdf"] == pymupdf.VersionBind
    assert (data["width"], data["height"], data["rotation"]) == (100, 200, 270)
    assert len(data["primitives"]) == len(page.primitives)

    loaded = load_page(out, source=src)  # с проверкой sha256 и версии
    assert [p.id for p in loaded.primitives] == [p.id for p in page.primitives]
    for a, b in zip(loaded.primitives, page.primitives):
        assert (a.kind, a.layer, a.seqno, a.path, a.item, a.text) == \
            (b.kind, b.layer, b.seqno, b.path, b.item, b.text)
        flat = [v for pt in b.points for v in pt]
        assert [v for pt in a.points for v in pt] == pytest.approx(flat, abs=1e-4)
        assert a.bbox == pytest.approx(b.bbox, abs=1e-4)
        assert json.dumps(a.style) == json.dumps(b.style)
    # индекс и запросы работают и у загруженного листа
    box = (35, 85, 30, 30)
    assert {p.id for p in loaded.query(box)} == {p.id for p in page.query(box)}


def test_load_detects_changed_pdf_or_version(tmp_path):
    src = basic_page(tmp_path / "a.pdf")
    out = tmp_path / "a.json"
    save_page(extract_page(src, sheet="a"), out)
    other = basic_page(tmp_path / "b.pdf", rotate=90)
    with pytest.raises(ValueError, match="sha256"):
        load_page(out, source=other)
    data = json.loads(out.read_text(encoding="utf-8"))
    data["pymupdf"] = "0.0.1"
    out.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="PyMuPDF"):
        load_page(out, source=src)
    assert load_page(out).sheet == "a"  # без исходника не проверяем


def test_cli_out_writes_one_file_per_sheet(tmp_path):
    folder = tmp_path / "drawings"
    folder.mkdir()
    basic_page(folder / "a.pdf")
    basic_svg(folder / "s.svg")
    main([str(folder), "--out", str(tmp_path / "sheets")])
    assert sorted(f.name for f in (tmp_path / "sheets").iterdir()) == ["a.json", "s.json"]
    assert load_page(tmp_path / "sheets" / "s.json").sheet == "s"
