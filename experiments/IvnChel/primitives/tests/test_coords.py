"""Тесты перевода рамок CVAT (пиксели растра 200 dpi) в единицы страницы и обратно (шаг 2)."""

import json
import sys
from pathlib import Path

import pymupdf
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from coords import PageFrame, load_coco_boxes, page_boxes, rotated_aabb, sheet_key  # noqa: E402

ANNOTATIONS = Path(__file__).resolve().parents[4] / "datasets" / "labeled-dataset" / "annotations"


def frame_for(width, height, rotate=0, dpi=200):
    doc = pymupdf.open()
    page = doc.new_page(width=width, height=height)
    if rotate:
        page.set_rotation(rotate)
    pix = page.get_pixmap(dpi=dpi)
    return PageFrame.from_page(page, pix.width, pix.height), page


@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
def test_px_page_px_roundtrip(rotate):
    frame, _ = frame_for(1190.55, 841.89, rotate)
    for box in [(0.0, 0.0, 10.0, 10.0), (1234.5, 678.25, 55.5, 20.0), (3000.0, 2000.0, 300.0, 1.0)]:
        pt = frame.px_to_pt(box)
        assert frame.pt_to_px(pt) == pytest.approx(box, abs=1e-9)
        raw = frame.visible_to_raw(pt)
        assert frame.raw_to_visible(raw) == pytest.approx(pt, abs=1e-9)


def test_scale_is_exact_200_dpi_even_with_rounded_image_size():
    frame, _ = frame_for(1190.55, 841.89)  # растр 3308×2339: размер округлён вверх
    assert (frame.image_w, frame.image_h) == (3308, 2339)
    assert frame.dpi == 200 and frame.scale == pytest.approx(200 / 72)
    assert frame.px_to_pt((200, 100, 200, 200)) == pytest.approx((72, 36, 72, 72))


def test_inconsistent_image_size_is_rejected():
    doc = pymupdf.open()
    page = doc.new_page(width=1000, height=500)
    with pytest.raises(ValueError):
        PageFrame.from_page(page, 2778, 2000)  # по ширине 200 dpi, по высоте — нет


def test_box_on_rotated_page_matches_drawing(tmp_path):
    """Рамку находим на растре повёрнутой страницы (как CVAT), переводим и сравниваем с рисунком."""
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=200)
    drawn = pymupdf.Rect(300, 40, 340, 60)  # в координатах неповёрнутой страницы
    page.draw_rect(drawn, color=None, fill=(0, 0, 0))
    page.set_rotation(270)
    pix = page.get_pixmap(dpi=200)
    xs, ys = [], []
    data, n = pix.samples, pix.n
    for y in range(pix.height):
        row = y * pix.stride
        for x in range(pix.width):
            if data[row + x * n] < 128:
                xs.append(x)
                ys.append(y)
    box_px = (min(xs), min(ys), max(xs) + 1 - min(xs), max(ys) + 1 - min(ys))
    frame = PageFrame.from_page(page, pix.width, pix.height)
    raw = frame.visible_to_raw(frame.px_to_pt(box_px))
    assert raw == pytest.approx((300, 40, 40, 20), abs=72 / 200 + 1e-6)


def test_rotated_aabb():
    assert rotated_aabb((10, 20, 40, 10), 0) == (10, 20, 40, 10)
    assert rotated_aabb((10, 20, 40, 10), 90) == pytest.approx((25, 5, 10, 40))
    assert rotated_aabb((10, 20, 40, 10), 270) == pytest.approx((25, 5, 10, 40))
    assert rotated_aabb((10, 20, 40, 10), 180) == pytest.approx((10, 20, 40, 10))
    s = 2 ** 0.5 / 2
    expected = (5 - 10 * s, 5 - 10 * s, 20 * s, 20 * s)
    assert rotated_aabb((0, 0, 10, 10), 45) == pytest.approx(expected)


def test_sheet_key():
    assert sheet_key("02_renee_house000000000.jpeg-1.jpg") == "02_renee_house"
    assert sheet_key("04_lakeview[1]000000000.jpeg-1.jpg") == "04_lakeview"
    assert sheet_key("canada_E000_legend.png") == "canada_E000_legend"
    assert sheet_key("04_usc_E1.1_lighting_plan.png") == "04_usc_E1.1_lighting_plan"


def test_load_real_annotations_from_git():
    sheets = load_coco_boxes(sorted(ANNOTATIONS.glob("*.json")))
    assert "03_washoe_house" not in sheets  # не размечен
    assert len(sheets) == 24
    counts = {"object": 0, "legend_item": 0}
    for sheet in sheets.values():
        for ann in sheet.annotations:
            counts[ann.category] += 1
    assert counts == {"object": 719 + 1189, "legend_item": 135 + 253}
    lake = sheets["04_lakeview"]
    assert (lake.image_w, lake.image_h) == (7200, 4800)
    assert all(isinstance(a.coco_id, int) for a in lake.annotations)


def test_page_boxes_convert_and_keep_ids(tmp_path):
    coco = {
        "categories": [{"id": 1, "name": "object"}, {"id": 2, "name": "legend_item"}],
        "images": [{"id": 1, "width": 556, "height": 278, "file_name": "x000000000.jpeg-1.jpg"}],
        "annotations": [
            {"id": 11, "image_id": 1, "category_id": 2, "bbox": [100, 50, 20, 10],
             "attributes": {"legend_id": "7", "rotation": 0.0}},
            {"id": 12, "image_id": 1, "category_id": 1, "bbox": [200, 100, 40, 20],
             "attributes": {"legend_id": 7, "rotation": 90.0}},
        ],
    }
    path = tmp_path / "c.json"
    path.write_text(json.dumps(coco))
    sheet = load_coco_boxes([path])["x"]
    frame, _ = frame_for(200, 100)
    boxes = page_boxes(frame, sheet)
    legend, obj = boxes
    assert (legend.coco_id, legend.category, legend.legend_id) == (11, "legend_item", "7")
    assert legend.bbox == pytest.approx((36, 18, 7.2, 3.6))
    assert obj.legend_id == "7" and obj.rotation == 90.0
    # повёрнутая в CVAT рамка 40×20 → описанная рамка 20×40 вокруг того же центра
    assert obj.bbox == pytest.approx(frame.px_to_pt((210, 90, 20, 40)))
