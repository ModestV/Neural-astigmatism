"""Тесты эталонов из легенды (шаг 3): знак в ячейке таблицы → эталон без линий ячейки."""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract import extract_page, sample_points  # noqa: E402
from synth import basic_page, legend_table, lone_rect_symbol  # noqa: E402
from templates import extract_template, legend_sheet_for, normalized  # noqa: E402

# Знак в ячейке: окружность (4 кривые) + 2 отрезка креста + текст «S».
SYMBOL_KINDS = sorted(["cubic"] * 4 + ["line"] * 2 + ["text"])


def kinds(page, ids):
    prims = page.by_id()
    return sorted(prims[i].kind for i in ids)


def to_visible(page_rotation, box, raw_width=300.0):
    """Рамка неповёрнутой страницы → видимая для /Rotate 270: точка (x, y) → (y, W − x)."""
    x, y, w, h = box
    if page_rotation == 0:
        return box
    assert page_rotation == 270
    return (y, raw_width - x - w, h, w)


@pytest.mark.parametrize("separate_cells", [False, True])
@pytest.mark.parametrize("rotate", [0, 270])
def test_symbol_in_table_cell(tmp_path, separate_cells, rotate):
    path, cells = legend_table(tmp_path / "t.pdf", separate_cells, rotate)
    page = extract_page(path, sheet="t")
    for k, cell in enumerate(cells):
        box = to_visible(rotate, cell)  # рамка эталона совпадает с ячейкой — худший случай
        t = extract_template(page, box, legend_id=str(k + 1), coco_id=100 + k)
        assert kinds(page, t.primitives) == SYMBOL_KINDS, (k, t)
        texts = [page.by_id()[i].text for i in t.primitives if page.by_id()[i].kind == "text"]
        assert texts == ["S"]  # описание «Socket outlet» справа не попало
        assert t.legend_id == str(k + 1) and t.coco_id == 100 + k and t.sheet == "t"
        if separate_cells:
            # выкинуты четыре стороны ячейки и стороны соседних ячеек на общей границе
            neighbours = 2 if k == 1 else 1
            assert kinds(page, t.dropped) == ["line"] * (4 + neighbours)
        assert not t.flags


def test_lone_rectangle_symbol_is_kept(tmp_path):
    """Знак-прямоугольник вдоль краёв рамки — не линия таблицы: к нему снаружи ничего не примыкает.
    """
    path, box = lone_rect_symbol(tmp_path / "r.pdf")
    page = extract_page(path, sheet="r")
    t = extract_template(page, box, legend_id="1")
    assert kinds(page, t.primitives) == ["line", "rect"]
    assert t.dropped == []
    # но прямоугольник по самой рамке может оказаться и рамкой ячейки — помечаем для проверки
    assert t.flags == ["frame"]


def test_word_from_shared_text_line(tmp_path):
    """Знак «VP» и описание в одной строке PDF: в эталон попадает только слово «VP»."""
    page = extract_page(basic_page(tmp_path / "a.pdf"), sheet="a")
    vp, = [p for p in page.primitives if p.text == "VP"]
    x, y, w, h = vp.bbox
    t = extract_template(page, (x - 0.5, y + 0.5, w + 1, h - 1), legend_id="1")  # рамка по буквам
    assert [page.by_id()[i].text for i in t.primitives] == ["VP"]
    assert "text_only" in t.flags


def test_empty_box_is_flagged(tmp_path):
    path, _ = lone_rect_symbol(tmp_path / "r.pdf")
    page = extract_page(path, sheet="r")
    t = extract_template(page, (150, 70, 20, 20), legend_id="1")
    assert t.primitives == [] and "empty" in t.flags


def test_normalized_center_and_diagonal(tmp_path):
    path, cells = legend_table(tmp_path / "t.pdf", separate_cells=False)
    page = extract_page(path, sheet="t")
    t = extract_template(page, cells[0], legend_id="1")
    norm = normalized(t, page, step=0.25)
    assert set(norm) == set(t.primitives)
    pts = [p for pid, ps in norm.items() if page.by_id()[pid].kind != "text" for p in ps]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    assert math.hypot(max(xs) - min(xs), max(ys) - min(ys)) == pytest.approx(1, abs=0.02)
    assert (max(xs) + min(xs)) / 2 == pytest.approx(0, abs=0.02)
    # нормировка обратима: center + diag дают исходные точки
    pid = next(i for i in t.primitives if page.by_id()[i].kind == "line")
    back = [(x * t.diag + t.center[0], y * t.diag + t.center[1]) for x, y in norm[pid]]
    assert back == pytest.approx(sample_points(page.by_id()[pid], 0.25 * t.diag))


def test_same_template_on_rotated_and_plain_page(tmp_path):
    plain_path, cells = legend_table(tmp_path / "p.pdf", separate_cells=True)
    rot_path, _ = legend_table(tmp_path / "r.pdf", separate_cells=True, rotate=270)
    plain, rot = extract_page(plain_path, sheet="p"), extract_page(rot_path, sheet="r")
    a = extract_template(plain, cells[1], legend_id="2")
    b = extract_template(rot, to_visible(270, cells[1]), legend_id="2")
    # те же элементы путей (номер пути/элемента), отличается только имя листа
    assert [i.split("/", 1)[1] for i in a.primitives] == [i.split("/", 1)[1] for i in b.primitives]


def test_legend_sheet_for_svg_families():
    legends = ["canada_E000_legend", "usc_E0.01_legend", "va_FX001_legend", "wisd_E0.0_legend",
               "worcester_FAN-001_legend"]
    assert legend_sheet_for("01_worcester_FA-101_fire_alarm_west", legends) == \
        "worcester_FAN-001_legend"
    assert legend_sheet_for("08_canada_E400_ancillary_systems", legends) == "canada_E000_legend"
    assert legend_sheet_for("va_FX001_legend", legends) == "va_FX001_legend"
    assert legend_sheet_for("04_lakeview", legends) == "04_lakeview"  # PDF: легенда на том же листе
